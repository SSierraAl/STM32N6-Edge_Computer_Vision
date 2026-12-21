# Board benchmark: INT8 variants on the STM32N6

This folder measures how different ways of converting a detector to 8-bit integers behave on the NUCLEO-N657X0-Q: accuracy, time per image, flash and RAM. The results are explained step by step in [Notebook 04](../Notebooks/04_INT8_Board_Benchmark_STM32N6.ipynb).

## What is in here

| Folder | Content | In the repository |
|---|---|---|
| `tools/` | All scripts. Each file starts with a short description and its usage line | yes |
| `cfg/` | Compiler profiles, loader settings, lists of variants for the board | yes |
| `results/` | Collected numbers as JSON. The notebook reads only these | yes |
| `data/`, `work/`, `variants/`, `logs/` | Images, model files, one folder per board run, logs. Several GB | no |

The files in `cfg/`:

| File | Purpose |
|---|---|
| `neural_art.json`, `nucleo.mpool` | Compiler profiles and the memory map of the board. All variants use `nucleo-O3`; `nucleo-O3-sm` adds `--expand-softmax` |
| `config.json` | Paths of the ST tools for ST's `n6_loader.py`. Adjust them on another computer |
| `chain*.txt` | Lists of variants for `run_chain.sh`, one measurement series each |
| `queue.txt` | Commands for `queue.sh`, one per line |

## Measure one variant on the board

Connect the ST-Link USB port. Jumpers for development mode: JP1 on 1, JP2 on 2. Then:

```bash
cd board-benchmark
bash tools/run_variant.sh my_variant work/my_model_qdq.onnx 100 256
python tools/summarize.py collect
```

The script compiles the model for the Neural-ART accelerator, loads it into RAM, sends 100 test images over the serial port and scores the raw outputs. One run takes about ten minutes. The result is in `variants/my_variant/result.json`.

To measure several variants, write one line per variant into a file in `cfg/` (name, model file, size) and run `bash tools/run_chain.sh cfg/<file>`. A run that ends with a serial timeout is repeated up to three times. `tools/queue.sh` works through `cfg/queue.txt` whenever the board is free. It always starts at the first line, so replace the old lines before you start it.

## Build a quantized model

```bash
python tools/build_onnx.py ../yolov8n.pt 256 work/yolov8n_256d decoupled   # FP32 ONNX, split outputs, decoupled head
python tools/quant_qdq.py work/yolov8n_256d_split.onnx work/q.onnx Percentile
python tools/silu_clip.py work/q.onnx work/q_silu.onnx 6                   # SiLU-aware lower bound
python tools/sig_clip.py work/q_silu.onnx work/q_final.onnx 8              # Sigmoid-aware lower bound
python tools/pcval.py work/q_final.onnx                                    # accuracy on 200 held-out images on the PC
```

Use the project environment (`../.venv`) for these scripts.

## Accuracy on many images (PC)

With the 100 board images, the 95 % interval of a difference between two variants is about ±1.6 mAP points, so most differences are not significant. The board computes like the PC (`validate_target.sh`: cosine 0.994–0.9999 between board and PC outputs; the board mAP recomputed from `board.npz` matches the PC path). `tools/pceval_large.py` therefore measures the accuracy of the variants with ONNX Runtime on many more COCO images (TFLite files with the TensorFlow Lite interpreter). Time, flash and RAM still come from the board.

| Set | Images (index in the sorted val2017 file list, starting at 0) | Variants |
|---|---|---|
| A | 300–499 and 764–4999, 4436 images | every variant that starts from the official COCO weights and is only quantized |
| B | 300–499, 200 images (the board test images) | in addition QAT and the SiLU/ReLU6 fine-tuned models |

Set A leaves out every image that helped to build a variant: 0–299 (calibration), 500–563 (TAAC range choice) and 564–763 (the PC set of `pcval.py`, used to choose the clipping bounds). QAT trains on 1000–4999 and keeps its best step on 800–895, the fine-tuned models train on 500–4999, so these are reported on B only.

```bash
cd board-benchmark
nice ../.venv/bin/python tools/pceval_large.py check   # letterbox and four values of results/pc_results.json reproduced
nice ../.venv/bin/python tools/pceval_large.py run     # every variant, one after the other; finished ones are skipped
nice ../.venv/bin/python tools/pceval_large.py stats   # results/large_eval.json
```

`run` keeps only the detections after NMS, per image, in `work/large_eval/<variant>.npz` (5–30 MB each) and caches the 256 px images once as a 0.87 GB memmap. `stats` adds 95 % intervals from 1000 bootstrap resamples of the images; both variants of a comparison are resampled with the same images. Board variants that differ only in compiler options run the same model file and share its PC result (`aliases` in the JSON). In a checkout without `data/` and `work/`, set `STM32N6_BB_DATA` as for the figures.

## Cut head: decoding on the CPU

A cut-head model ends after the last convolution of each head branch and returns six INT8 tensors. `tools/cut_head.py <source_qdq.onnx> <cut_qdq.onnx>` builds it from a split-output QDQ model and keeps its quantization parameters; the measured variants are listed in `cfg/chainCut*.txt`. `run_variant.sh` decodes them on the PC with `tools/decode_cut.py` before scoring, so the board latency of these variants is the network alone.

`cut_decode/yolo_cut_decode.c` is the same decoding in plain C99 for the Cortex-M55: the score threshold is applied to the INT8 class values, sigmoid and exp come from two 256-entry tables, and the box is computed only for anchors that pass. `tools/decode_cut_c_check.py <variant> [size]` builds it for the PC and compares it with `decode_cut.py` on the stored board outputs (`results/decode_cut_c_check_<variant>.json`). The boxes of both paths differ by float rounding only (below 0.0001 px); with 100 images this can still flip one NMS decision and move mAP50-95 by a few tenths of a point, which the check reports. To time this code on the board, build the decode benchmark of the camera application and run it (development mode, no camera needed):

```bash
../.venv/bin/python tools/decode_bench_data.py variants/decode_bench/decode_bench_data.bin v8n_cut_split_percentile_silu6:256 v8n_320_cut_split_percentile_silu6:320
make -C ../Application/NUCLEO-N657X0-Q -j2 SCR_LIB_SCREEN_ITF=UVCL APP_DECODE_BENCH=1     # goes to build_decodebench/
.bbvenv/bin/python tools/decode_bench_run.py                                             # results/decode_bench.json
```

`decode_bench_data.py` takes the stored INT8 board outputs of two images per variant (median and largest number of anchors above 0.25). `decode_bench_run.py` loads the firmware into SRAM, stops it at the start of the benchmark, writes the test data into the RAM of the NPU with the debugger and reads the result lines. The firmware decodes each image for both tensor layouts, built with `-Os` (like the application) and `-O3`, at three thresholds, and counts CPU cycles; every run is checked against the PC run of the same C code. Measured at 800 MHz and threshold 0.25: 1.1 to 2.3 ms per image at 256 px and 1.8 to 3.2 ms at 320 px for the decoding, below 0.04 ms for the NMS. This is the decoding alone on stored outputs; the camera application does not run a cut-head model yet.

## Figures

`tools/make_figures.py` draws the figures of the study from `results/`, `variants/` and the training runs and writes them to `docs/figures/` (PNG, kept in git, and PDF for print), together with `captions.md`. Notebook 04 shows the PNGs.

```bash
../.venv/bin/python tools/make_figures.py                   # all figures, about 90 s (bootstrap cached after the first run)
../.venv/bin/python tools/make_figures.py fig_resolution    # only the named figures
```

`variants/`, `work/`, `../detection-runs/` and the `.pt` files are not in git. In a checkout without them, set `STM32N6_BB_DATA`, `STM32N6_RUNS` and `STM32N6_WEIGHTS` to the folders that hold them (see the docstring of the script).

## End-to-end timing on the board

The benchmark above times the network alone, on ST's validation firmware. The camera application in [`Application/NUCLEO-N657X0-Q`](../Application/NUCLEO-N657X0-Q) can time its whole loop: camera, pre-processing, inference, post-processing and drawing. Its timing build marks seven points in every frame with the CPU cycle counter and prints a summary every 100 frames on the ST-Link serial port. Without the switch the firmware is byte-identical to the normal build.

Build the timing firmware. The Makefile needs GNU Make 4 or newer; macOS ships 3.81, STM32CubeIDE contains a newer one (`plugins/com.st.stm32cube.ide.mcu.externaltools.make.*/tools/bin`). Put it and Arm GCC on PATH:

```bash
cd Application/NUCLEO-N657X0-Q
make -j2 SCR_LIB_SCREEN_ITF=UVCL APP_TIMING_LOG=1          # same as: make timing
make sign SCR_LIB_SCREEN_ITF=UVCL APP_TIMING_LOG=1 SIGNER='STM32_SigningTool_CLI -align'   # only for a flash boot
```

The timing build goes to `build_timing/` instead of `build/`, so its objects never mix with the normal build. The result is `build_timing/Application/NUCLEO-N657X0-Q/Project.elf` (and `Project_sign.hex`).

Run it in development mode, with the same jumpers as the benchmark (JP1 on 1, JP2 on 2) and the camera module attached:

```bash
cd board-benchmark
.bbvenv/bin/python tools/app_e2e_run.py --dry-run      # prints every command, touches nothing
.bbvenv/bin/python tools/app_e2e_run.py --uvc-open     # about 2 minutes
```

The script connects once under reset, writes the model data to the external flash at `0x70380000`, loads the ELF into SRAM with ST's GDB server and starts it, like `n6_loader.py` starts the benchmark firmware. It then reads six summaries from the serial port (115200 baud), drops the first one (it contains the 4 s welcome screen and the settling of the exposure) and writes `results/app_e2e_<name>.json`; the raw serial log stays in `variants/app_e2e/<name>/`. The benchmark keeps its weights at `0x71000000` and above, so the application's model data at `0x70380000` (3.5 MB) and the benchmark data do not overlap and no jumper changes between the two. `--skip-model-flash` saves the write when the model data is already there. `--uvc-open` only records that the USB video stream was open: connect the USB port CN8 to the PC and open the camera in a video app. The stream adds the USB transfer to the interrupt load, as in normal use. Point the camera at a scene with a few COCO objects (a person, a cup); post-processing time grows with the number of detections.

`--mode flash` writes the FSBL, the signed application and the model data instead. Then JP2 goes to position 1 and the board is power-cycled; afterwards JP2 goes back to 2 for the benchmark.

| Stage | Measured from → to | Contains |
|---|---|---|
| `isp` | loop start → ISP update done | ISP statistics and the exposure and white-balance algorithms |
| `capture` | → frame received | NN snapshot request and waiting for the next camera frame (30 fps) |
| `pre` | → pre-processing done | crop and cache maintenance; empty at 256 px, where the camera writes the network input directly |
| `infer` | → inference done | `Run_Inference`: all NPU epochs and the software epochs on the CPU |
| `post` | → post-processing done | decoding, score filter, NMS, mask reconstruction |
| `display` | → display done | drawing boxes, masks and text, cache clean, layer reload |
| `loop` | loop start → display done | the six stages together |
| `latency` | frame received → display done | processing delay of one camera frame on the board |
| `period` | loop start → next loop start | one frame of throughput (`fps` = 1 / mean period) |

Every value is given as minimum, mean, maximum and standard deviation in microseconds. Interrupt handlers count in the stage they interrupt: the camera interrupts and the screen update, which blends the two layers with DMA2D and converts each screen frame to YUV on the CPU, run inside the loop. Not included: exposure and readout in the sensor before "frame received", and the USB transfer and the PC's display after "display done".

The summary is printed only every 100 frames and outside the measured stages; printing every frame would add about 60 ms of blocking UART output to each loop. The period that contains a print is left out. The CPU waits with WFE while the NPU runs; the timing build keeps the CPU clock running in that sleep (DBGMCU `DBG_SLEEP`), so the cycle counter also counts during the inference. Two checks in the JSON confirm the clocks: `clock_check` compares the sum of the periods (cycle counter) with SysTick over the same frames, and `host_check` compares the time between two summaries on the PC with what the board reports plus the printing time.

### Running the INT8 detector in the camera application

The application runs the bundled YOLOv8n-seg model. The ST post-processing library also has a YOLOv8 detector decoder (`POSTPROCESS_OD_YOLO_V8_UI`, wrapper `Middlewares/ai-postprocessing-wrapper/app_postprocess_od_yolov8_ui.c`, library `od_pp_yolov8.c`; the Makefile already compiles both). Here is what it takes to run one of our detectors with it instead. Not done yet: it needs a different ST Edge AI runtime and a board test.

**Model contract.** The decoder expects one signed 8-bit output of shape `[1, 4 + classes, anchors]`, stored attribute by attribute: box centre x, y, width and height (normalized to 0..1), then one score per class (0..1, no objectness). Boxes and scores share one scale and zero point, which the wrapper reads from the network at start-up. The input is the camera's 256 × 256 RGB image as `uint8`, channels last. Our `*_full_*` models match: `build_onnx.py` exports the head with boxes divided by the image size, and the compiler keeps the quantized output. A trial generation of `work/yolov8n_256_full_MinMax_qdq.onnx` with the application's profile gives input `uint8 [1,256,256,3]` (scale 1/255, zero point 0) and output `int8 [1,84,1344]` (scale 0.00598, zero point −119). The same holds for the other `full` variants (Percentile, Entropy), `yolov8n_256_ulstedgeai_qdq.onnx`, the TFLite exports and YOLO11n. Models at 192 or 320 px also match the contract, with 756 or 2100 anchors and the camera's network pipe set to that size. The `split` variants do not fit: they have three outputs, two of them `float32`. They would need their own decoder (`POSTPROCESS_CUSTOM`), even though they reach the best accuracy on the board. Models with a `float32` output would use `POSTPROCESS_OD_YOLO_V8_UF` instead.

**Generate with the application's profile, not the benchmark's.** The benchmark profile (`cfg/neural_art.json`, `nucleo.mpool`) lets the compiler place buffers in `cpuRAM2` from `0x34100000`, where the application keeps its own code and buffers (up to `0x3419C000`), and puts the weights at `0x71000000`. The application's profile (`Model/user_neuralart_NUCLEO-N657X0-Q.json`) leaves the application's RAM alone, puts weights at `0x70380000` and adds `--enable-epoch-controller`. With it the detector needs 624 KiB of activations (npuRAM4 and npuRAM5) and 3.02 MB of weights (`0x70380000`–`0x70684D70`). It runs in 108 epochs: 5 in software (Softmax of the box distribution, Dequantize, Sub, two Quantize), 6 hybrid and 97 on the NPU in 9 epoch-controller blobs. Both fit. The weights take the same flash region as the segmentation model, so only one of them can be programmed at a time, unless a copy of the memory pool moves the detector to, for example, `0x70700000`. That still ends below the benchmark's `0x71000000`.

**Runtime version.** The application contains the runtime of ST Edge AI Core 3.0 (`ll_aton` 1.1.3-8, `NetworkRuntime1100`). The benchmark uses ST Edge AI Core 4.0.1 (`ll_aton` 1.1.3-275, `NetworkRuntime1201`). Code generated by 4.0.1 does not compile against the 3.0 runtime: `network.c` stops with `#error "Possible mismatch in ll_aton library used"`, and the signatures of `LL_ATON_LIB_Concat` and `LL_ATON_LIB_DMA_DepthToSpace` have changed. It compiles against the 4.0 runtime. So either the model is generated with ST Edge AI Core 3.0, or the detector build uses the 4.0 runtime: `Inc/`, `Npu/` and `Lib/GCC/ARMCortexM55/NetworkRuntime1201_CM55_GCC.a`, with the source list of the 4.0 runtime. The `stai_*` calls in `main.c` are the same in both versions (`stai.h` differs only in the version number), so `main.c` itself would compile unchanged against either.

**Changes in the application.** In `app_config.h`, set `POSTPROCESS_TYPE` to `POSTPROCESS_OD_YOLO_V8_UI` and define `AI_OD_YOLOV8_PP_NB_CLASSES` (80), `AI_OD_YOLOV8_PP_TOTAL_BOXES` (1344), `AI_OD_YOLOV8_PP_MAX_BOXES_LIMIT`, and the confidence and IoU thresholds. The scale and zero point no longer come from the header. In `main.c`, `pp_params` becomes `od_yolov8_pp_static_param_t` and `pp_output` becomes `od_pp_out_t`. `Display_NetworkOutput` draws only boxes and labels from `od_pp_outBuffer_t`, without the mask loop; the box scaling stays as it is. Update the welcome text. In the Makefile, a switch `APP_DETECTOR=yolov8_od` selects the model folder, the runtime and its own build folder. The camera pipeline stays the same, because the input size and pixel format are the same. To keep the default firmware byte-identical, the `main.c` edits must not shift any line that holds an `assert`, as in the timing build. Expected effort is about a day plus one board session: check the boxes on the USB video, then `tools/app_e2e_run.py --name <model>` with the detector's ELF and model HEX (`--elf`, `--model-hex`).

**Until then.** The latency of one frame (`latency` = `pre` + `infer` + `post` + `display`) can be estimated from the segmentation run. `pre` does not depend on the model, and `display` is an upper bound, because the detector draws no masks. The detector's inference time comes from the benchmark (27.7 ms for `v8n_qdq_minmax`, without the epoch controller). Only its post-processing is unmeasured. The frame rate cannot be estimated this way. The snapshot waits for the next complete camera frame (30 fps), so `capture` and `period` depend on how the loop length falls relative to the camera's frame timing, and must be measured.

## Things that cost us time

- Do not train or run other heavy jobs on the computer during a board run. The serial transfer then times out.
- Keep the serial speed at 921600 baud. Higher speeds hang the ST-Link until the cable is unplugged.
- Connect once with `mode=UR` before the first load in development mode, or the programmer does not find the processor.
- The test images for the board (sorted val2017 index 300–499) and for the PC check (index 564–763) are never used for calibration. Fine-tuned models were trained on index 500–4999, so judge those on the board images only.
- AMD Quark on macOS looks for its extension as `.dylib` but builds `.so`. Link one to the other in `~/Library/Caches/torch_extensions/.../quark_custom_ops_stable_abi/`, or AdaRound and AdaQuant silently skip every layer.
