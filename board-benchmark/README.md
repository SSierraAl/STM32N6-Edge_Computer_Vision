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

## Things that cost us time

- Do not train or run other heavy jobs on the computer during a board run. The serial transfer then times out.
- Keep the serial speed at 921600 baud. Higher speeds hang the ST-Link until the cable is unplugged.
- Connect once with `mode=UR` before the first load in development mode, or the programmer does not find the processor.
- The test images for the board (COCO val2017 numbers 300–499) and for the PC check (565–764) are never used for calibration. Fine-tuned models were trained on numbers 500–4999, so judge those on the board images only.
- AMD Quark on macOS looks for its extension as `.dylib` but builds `.so`. Link one to the other in `~/Library/Caches/torch_extensions/.../quark_custom_ops_stable_abi/`, or AdaRound and AdaQuant silently skip every layer.
