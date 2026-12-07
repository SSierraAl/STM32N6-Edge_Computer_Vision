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

## Things that cost us time

- Do not train or run other heavy jobs on the computer during a board run. The serial transfer then times out.
- Keep the serial speed at 921600 baud. Higher speeds hang the ST-Link until the cable is unplugged.
- Connect once with `mode=UR` before the first load in development mode, or the programmer does not find the processor.
- The test images for the board (COCO val2017 numbers 300–499) and for the PC check (565–764) are never used for calibration. Fine-tuned models were trained on numbers 500–4999, so judge those on the board images only.
- AMD Quark on macOS looks for its extension as `.dylib` but builds `.so`. Link one to the other in `~/Library/Caches/torch_extensions/.../quark_custom_ops_stable_abi/`, or AdaRound and AdaQuant silently skip every layer.
