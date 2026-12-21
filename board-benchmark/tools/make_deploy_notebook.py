"""Writes Notebooks/05_Deploy_Detector_on_NUCLEO_N6.ipynb: a reproducible deployment example for one selected INT8 detector on the
NUCLEO-N657X0-Q in the style of ST's tutorials (export format, quantization, compilation, generated files, flashing, serial output,
inference time, memory, prediction quality). The notebook reads its numbers through deploy_example.py.
usage: make_deploy_notebook.py   (then run the notebook, or: jupyter nbconvert --to notebook --execute --inplace <file>)"""
import json, uuid
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "Notebooks/05_Deploy_Detector_on_NUCLEO_N6.ipynb"; cells = []
# md(t) appends a markdown cell with the text t, code(t) a code cell without outputs (they appear when the notebook is run).
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)})

md(r"""
# Deployment of an INT8 object detector on the NUCLEO-N657X0-Q

This notebook is a reproducible deployment example for one selected model: **YOLOv8n with the official COCO weights at 256 × 256 pixels, quantized to INT8 in the ONNX QDQ format**. It follows the structure of ST's deployment tutorials. Each step states its purpose, the command and the expected output. The outputs shown come from a real board run.

```
yolov8n.pt --export--> FP32 ONNX --quantize--> INT8 ONNX (QDQ) --stedgeai generate--> network.c + weights for external flash
           --n6_loader.py--> weights in external flash, NPU_Validation firmware in internal RAM
           --AiRunner over the ST-LINK serial port--> raw outputs + time per inference --PC--> boxes, mAP
```

The board runs ST's unmodified **NPU_Validation** firmware from ST Edge AI Core. The firmware receives one input image over the ST-LINK virtual serial port, runs one inference, and returns the output tensors together with the time and the CPU cycles it measured. Box decoding, non-maximum suppression and evaluation take place on the PC. This is the arrangement that `stedgeai validate --mode target` also uses. Integration into the camera application of this repository is outside the scope of this notebook (section 9).

| Setting | Effect |
| --- | --- |
| `RUN_ON_BOARD = False` (default) | No tool is started. Every output is read from the **recorded** board run in `board-benchmark/variants/v8n_split_percentile_silu6/`. The per-epoch profile and the board-against-PC comparison come from the `stedgeai validate` run for the same graph with plain Percentile calibration (section 6.3). Each output cell names its source. Without the data folders, for example in a fresh clone, the cells read the stored copy `board-benchmark/results/deploy_example_<variant>.json`. |
| `RUN_ON_BOARD = True` | Every section executes its step: compile, flash, run the test images, profile per epoch, score. New files go to `board-benchmark/variants/deploy_<variant>/`. About 15 minutes with the board connected. |
| `REBUILD_MODEL = True` | Sections 1 and 2 export and quantize the model again into `board-benchmark/work/deploy/`. |

The paragraphs headed **Expected output** and **Reading** quote the numbers of the recorded run of the selected model; a new board run or another variant shows its own numbers in the output cells. Background on the accelerator is in [Neural-ART description](../Doc/Neural-ART-Description-and-Operation.md). The study that led to the selected model is [Notebook 04](04_INT8_Board_Benchmark_STM32N6.ipynb).
""")

md(r"""
## 0. Prerequisites

**Hardware.** NUCLEO-N657X0-Q, connected through the USB port of its ST-LINK V3. The board must be in **development mode**: BOOT0/JP1 in position 1 and **BOOT1/JP2 in position 2**, then a reset. In development mode the debugger loads the firmware into internal RAM; the boot image in external flash is not used.

**Software.**

| Component | Version used | Role in this example |
| --- | --- | --- |
| ST Edge AI Core | 4.0.1 (Neural-ART compiler 1.1.3) | `stedgeai generate`, NPU_Validation project, `n6_loader.py`, AiRunner |
| STM32CubeProgrammer | 2.22.0 | Connection check, programming of the external flash |
| STM32CubeIDE tools | GNU Tools for STM32 14.3.rel1, ST-LINK GDB server | Build of the NPU_Validation firmware with `make`, load into RAM |
| Project environment `.venv` | Python 3.12, Ultralytics 8.3.88, ONNX 1.17, ONNX Runtime 1.21, PyTorch 2.5.1 | Export, quantization, decoding, mAP |
| Board environment `board-benchmark/.bbvenv` | numpy, pyserial, protobuf | ST's AiRunner (serial protocol) |

**Paths.** Tool locations for `n6_loader.py` are in `board-benchmark/cfg/config.json`. The ST Edge AI installation is taken from the environment variable `STEDGEAI_ROOT`. `STM32N6_BB_DATA` points to another checkout that holds `work/` and `variants/`; it serves only to read a recorded run.

**Data.** `python tools/prep_data.py 256` (in `board-benchmark/`) letterboxes COCO val2017 to 256 × 256 with grey padding (value 114). Images 0–299 form the calibration set `work/calib_u8_256.npy`. Images 300–499 form the test set `work/eval_u8_256.npy` with the boxes in `work/eval_gt_256.npy`; the board uses the first 100. The two sets never overlap. The script needs `data/val2017/` and the YOLO labels in `data/coco/labels/val2017/`.

**Duration of the recorded run.** Compilation about 20 s; flashing 19 s plus 8 s verification; firmware build and start 5 s; 100 test images 505 s; per-epoch validation with 10 images 88 s plus its own compilation and flashing.

**All steps on the board with one command** (from `Notebooks/`, board connected, no training or other heavy job on the computer):

```bash
DEPLOY_ON_BOARD=1 ../.venv/bin/jupyter-execute --inplace --timeout=3600 05_Deploy_Detector_on_NUCLEO_N6.ipynb
```

The command runs every cell with `RUN_ON_BOARD = True` and saves the notebook with the new outputs.
""")

code(r"""
from pathlib import Path
import os, sys, json, shlex, shutil, subprocess, time
import numpy as np, pandas as pd

RUN_ON_BOARD = False    # True: compile, flash and measure on the connected board. False: show the recorded run.
REBUILD_MODEL = False   # True: export and quantize again into work/deploy/. False: use the model file in work/.
RUN_ON_BOARD = RUN_ON_BOARD or os.environ.get('DEPLOY_ON_BOARD') == '1'      # one-command board run, see section 9
VARIANT = 'v8n_split_percentile_silu6'
N_IMAGES = 100          # test images sent to the board
N_VALIDATE = 10         # images for the per-epoch profile and the board-against-PC check
SHOW = [0, 1, 2, 3]     # test images drawn in section 6.5: the first four, not selected
SIZE = 256

HERE = Path.cwd().resolve()
REPO = HERE if (HERE / 'board-benchmark').is_dir() else HERE.parent
CODE = REPO / 'board-benchmark'                                             # scripts, settings, stored results (in git)
BB = Path(os.environ.get('STM32N6_BB_DATA', CODE)).resolve()                # images, model files, board runs (not in git)
ST = Path(os.environ.get('STEDGEAI_ROOT', '/Applications/ST/STEdgeAI-Thesis/4.0'))
STEDGEAI = Path(os.environ.get('STEDGEAI', ST / 'Utilities/macarm/stedgeai'))  # Linux: Utilities/linux, Windows: Utilities/windows
CFG = json.loads((CODE / 'cfg/config.json').read_text())                    # tool paths used by n6_loader.py
PROGRAMMER = Path(CFG['cubeProgrammerCLI_binary_path'])
BOARD_PYTHON = BB / '.bbvenv/bin/python'                                    # environment for ST's AiRunner
PROFILE = 'nucleo-O3'

RECIPES = {
    'v8n_split_percentile_silu6': {
        'label': 'YOLOv8n, 256 x 256, split outputs, Percentile calibration, SiLU-aware lower bound -6',
        'fp32': '{W}/yolov8n_256_split.onnx', 'qdq': '{W}/yolov8n_256_split_Percentile_qdq.onnx',
        'model': '{W}/yolov8n_256_split_Percentile_silu6_qdq.onnx', 'validate': 'variants/_validate_split_percentile/validate.log',
        'export': ['python tools/build_onnx.py ../yolov8n.pt 256 {W}/yolov8n_256'],
        'quantize': ['python tools/quant_qdq.py {W}/yolov8n_256_split.onnx {W}/yolov8n_256_split_Percentile_qdq.onnx Percentile',
                     'python tools/silu_clip.py {W}/yolov8n_256_split_Percentile_qdq.onnx {W}/yolov8n_256_split_Percentile_silu6_qdq.onnx 6']},
    'v8n_dsplit_percentile_silu6_sig8': {
        'label': 'YOLOv8n, 256 x 256, decoupled head, Percentile, SiLU bound -6, Sigmoid bound -8',
        'fp32': '{W}/yolov8n_256d_split.onnx', 'qdq': '{W}/yolov8n_256d_split_Percentile_qdq.onnx',
        'model': '{W}/yolov8n_256d_split_Percentile_silu6_sig8_qdq.onnx', 'validate': None,
        'export': ['python tools/build_onnx.py ../yolov8n.pt 256 {W}/yolov8n_256d decoupled'],
        'quantize': ['python tools/quant_qdq.py {W}/yolov8n_256d_split.onnx {W}/yolov8n_256d_split_Percentile_qdq.onnx Percentile',
                     'python tools/silu_clip.py {W}/yolov8n_256d_split_Percentile_qdq.onnx {W}/yolov8n_256d_split_Percentile_silu6_qdq.onnx 6',
                     'python tools/sig_clip.py {W}/yolov8n_256d_split_Percentile_silu6_qdq.onnx {W}/yolov8n_256d_split_Percentile_silu6_sig8_qdq.onnx 8']},
}
R = RECIPES[VARIANT]; W = 'work/deploy' if REBUILD_MODEL else 'work'
path = lambda key: BB / R[key].format(W=W)
RUN = BB / 'variants' / (f'deploy_{VARIANT}' if RUN_ON_BOARD else VARIANT)
VAL = (BB / 'variants' / f'_validate_deploy_{VARIANT}' / 'validate.log') if RUN_ON_BOARD else (BB / R['validate'] if R['validate'] else None)

sys.path.insert(0, str(CODE / 'tools'))
import deploy_example as dx, nbhelp as nb
dx.setup(VARIANT, BB, ST, REPO)
if RUN_ON_BOARD or REBUILD_MODEL:
    assert BB == CODE.resolve(), 'The scripts in board-benchmark/tools read work/ next to themselves. Unset STM32N6_BB_DATA for board or rebuild mode.'

def sh(cmd, cwd, log, env=None, timeout=3600):
    # Runs one step: shows the command, writes the full output to log, shows its last lines, stops on an error.
    # The output goes to a file, not a pipe: n6_loader.py starts a GDB server that may keep a pipe open after the loader has finished.
    cmd = [str(c) for c in cmd]; print('$', dx.clean(' '.join(cmd)))
    with open(log, 'w') as f:
        rc = subprocess.run(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode
    out = Path(log).read_text(errors='replace')
    print(dx.clean('\n'.join(out.replace('\r', '\n').splitlines()[-12:])))
    if rc: raise RuntimeError(f'step failed with exit code {rc}; full output in {dx.clean(str(log))}')
    return out

def tool(cmd):
    # A 'python tools/...' line of the recipe, run with the interpreter of this notebook inside board-benchmark/.
    args = shlex.split(cmd.format(W=W))[1:]
    sh([sys.executable] + args, cwd=BB, log=BB / W / (Path(args[0]).stem + '.log'))

def note(*keys):
    # Every output names its source: a new board run, the recorded run, or the stored copy.
    kind = 'NEW BOARD RUN' if RUN_ON_BOARD else 'RECORDED'
    print(f'[{kind}] {dx.source(*keys)}')

print('mode       :', 'board, new run' if RUN_ON_BOARD else 'recorded, no tool is started')
print('model      :', R['label'])
print('run folder :', dx.clean(str(RUN)), '' if RUN.exists() else '(not present, the stored copy is used)')
""")

code(r"""
# Prerequisite check. In recorded mode missing tools are only reported; board mode needs all of them.
from importlib.metadata import version
checks = [('ST Edge AI Core (stedgeai)', STEDGEAI), ('STM32_Programmer_CLI', PROGRAMMER), ('GNU Tools for STM32 (gcc)', Path(CFG['gcc_binary_path'])),
          ('ST-LINK GDB server', Path(CFG['gdb_server_path'])), ('NPU_Validation project', ST / 'Projects/STM32N6570-DK/Applications/NPU_Validation'),
          ('n6_loader.py', ST / 'scripts/N6_scripts/n6_loader.py'), ('AiRunner', ST / 'scripts/ai_runner/stm_ai_runner'),
          ('board Python (.bbvenv)', BOARD_PYTHON), ('calibration images', BB / 'work/calib_u8_256.npy'),
          ('test images and boxes', BB / 'work/eval_u8_256.npy'), ('INT8 model', path('model'))]
tab = pd.DataFrame([{'item': k, 'present': p.exists(), 'path': dx.clean(str(p))} for k, p in checks]).set_index('item')
display(tab)
print('Python packages:', ', '.join(f'{p} {version(p)}' for p in ('ultralytics', 'onnx', 'onnxruntime', 'torch', 'numpy')))
if RUN_ON_BOARD:
    assert tab['present'].all(), 'install or configure the missing items first'
    v = subprocess.run([str(STEDGEAI), '--version'], capture_output=True, text=True); print((v.stdout + v.stderr).strip().splitlines()[0])
""")

md(r"""
## 1. Model selection and export format

### 1.1 Selected model

The example uses the best board result of [Notebook 04](04_INT8_Board_Benchmark_STM32N6.ipynb) that needs the fewest preparation steps. The table lists the candidates as measured on the board with the same 100 test images.
""")
code(r"""
cand = {'v8n_tflite_perchannel': 'TFLite, per-channel (previous path)', 'v8n_split_percentile': 'QDQ, split outputs, Percentile',
        'v8n_split_percentile_silu6': 'QDQ, split, Percentile + SiLU bound (selected)',
        'v8n_dsplit_percentile_silu6_sig8': 'QDQ, decoupled head + SiLU bound + Sigmoid bound -8',
        'v8n_dsplit_percentile_silu6_sig6': 'QDQ, decoupled head + SiLU bound + Sigmoid bound -6'}
res = dx.results({k: BB / 'variants' / k / 'result.json' for k in cand})
print('[RECORDED] board runs of Notebook 04;', dx.source('candidates'))
pd.DataFrame([{'variant': cand[k], 'ms per image': round(r['ms'], 2), 'mAP50-95': round(r['mAP50-95'], 3), 'mAP50': round(r['mAP50'], 3),
               'P@0.25': round(r['P@0.25'], 2), 'R@0.25': round(r['R@0.25'], 2), 'flash MB': round(r['flash_weights'] / 1e6, 2),
               'RAM KiB': round(r['ram_activations'] / 1024), 'CPU epochs': r['sw_epochs']} for k, r in res.items()]).set_index('variant')
""")
md(r"""
**Selection.** Time, flash and RAM are the same for all QDQ rows. The SiLU-aware lower bound adds about 0.4 points mAP50-95 to plain Percentile at no cost on the board. The decoupled head with the Sigmoid bound −8 reaches 0.276, which is 0.1 points more. This difference lies far inside the scatter of about ±1 to 2 points that 100 test images allow (Notebook 04, section 6), and it requires a modified head and one more processing step. The row with the bound −6 (0.282) is not used: its cut-off score of 0.0025 lies above the evaluation threshold of 0.001, so part of the gain may come from scores without practical relevance (Notebook 04, section 9). Setting `VARIANT = 'v8n_dsplit_percentile_silu6_sig8'` runs this notebook with the decoupled head instead.

### 1.2 Export format: PyTorch → ONNX → ONNX QDQ

The PyTorch model is exported to FP32 ONNX (opset 17) and then quantized into an ONNX **QDQ** model. A QDQ model remains a floating-point graph. Every quantized tensor passes through a `QuantizeLinear` / `DequantizeLinear` pair that carries its scale and zero point. ST Edge AI Core reads these pairs and generates integer kernels for the Neural-ART accelerator.

**Why QDQ and not TFLite.** Both formats are accepted by ST Edge AI Core for the STM32N6. The QDQ path was chosen for four reasons:

1. Every scale and zero point is an explicit value in the file. The calibration method can be chosen freely, and single value ranges can be corrected after calibration (section 2). With TFLite the converter decides.
2. On the board the QDQ model reaches the accuracy and speed of the best TFLite export (Notebook 04, sections 2 and 3), so the switch costs nothing.
3. YOLO11n returns practically no detections through the TFLite path on the board (mAP 0.001) but works through QDQ (Notebook 04, section 13).
4. ST's Neural-ART documentation accepts quantized TFLite and ONNX QDQ models and names the same scheme for both: 8-bit weights and activations, signed symmetric weights per channel, signed asymmetric activations (`ss/sa per channel`).

The price is one compiler option. ONNX models are channel-first (NCHW). `--inputs-ch-position chlast` in section 3 gives the generated C model a channel-last input (NHWC), which matches the byte order of an RGB image.

**Changes to the YOLOv8 head.** `build_onnx.py` exports the head in the form that Ultralytics uses for TFLite: box coordinates are normalized to 0–1 instead of pixels. In INT8, boxes in pixels (0–256) and class scores (0–1) would otherwise share one scale, and the scores would lose almost all of their 256 steps. The script also removes the final `Concat`, so boxes and scores leave the model as separate tensors, each with its own scale.

**Command** (in `board-benchmark/`, project environment):
""")
code(r"""
for c in R['export']: print('$', c.format(W=W))
if REBUILD_MODEL:
    (BB / W).mkdir(parents=True, exist_ok=True)
    for c in R['export']: tool(c)
fp32 = dx.onnx_summary('onnx_fp32', path('fp32')); note('onnx_fp32')
print(f"\n{fp32['file']}: {fp32['MB']} MB, opset {fp32['opset']}, {fp32['nodes']} nodes")
print('input  :', *[f"{t['name']} {t['shape']}" for t in fp32['inputs']])
for t in fp32['outputs']: print('output :', t['name'], t['shape'])
print('operators:', ', '.join(f'{k} {v}' for k, v in fp32['ops'].items()))
""")
md(r"""
**Expected output.** One float input `images` of shape 1 × 3 × 256 × 256 with values 0–1, and three outputs over 1344 candidate positions: box centre x, y (`Div_1`, 1 × 2 × 1344), box width and height (`Sub_1`, 1 × 2 × 1344), and 80 class scores after the Sigmoid (1 × 80 × 1344). All values are normalized to 0–1. The 1344 positions are the cells of the three detection grids at strides 8, 16 and 32: 32² + 16² + 8². The file `*_full.onnx` written next to it keeps the joint output (1 × 84 × 1344) and is not used here.
""")

md(r"""
## 2. Quantization

**Scheme.** The Neural-ART accelerator executes 8-bit integer operators. The quantization follows the scheme that ST's documentation names for the Neural-ART compiler (`ss/sa per channel`):

| Tensor | Type | Granularity | Range |
| --- | --- | --- | --- |
| Weights | int8 | one scale per output channel | symmetric (zero point 0) |
| Biases | int32 | one scale per output channel | scale = input scale × weight scale |
| Activations | int8 | one scale per tensor | asymmetric (zero point from calibration) |

**Calibration.** ONNX Runtime runs calibration images through the FP32 model and records the value range of every activation tensor. `quant_qdq.py` uses the **Percentile** method (99.999 %), which ignores the most extreme values instead of stretching the 256 steps over a single outlier. Percentile keeps histograms in memory, so it uses the first 100 of the 300 calibration images (COCO val2017 images 0–299, letterboxed to 256 × 256). The board test images are never used for calibration.

**SiLU-aware lower bound.** Most convolution outputs feed a SiLU activation. SiLU maps every value below about −6 to practically zero, yet calibration measured lower bounds down to −110 for some of these tensors. `silu_clip.py` raises the lower bound of such tensors to −6 and recomputes scale and zero point. The steps become about twice as fine for the values that matter. The graph is not changed, so time and memory on the board stay the same (Notebook 04, section 8).

**Commands** (in `board-benchmark/`, project environment):
""")
code(r"""
for c in R['quantize']: print('$', c.format(W=W))
if REBUILD_MODEL:
    for c in R['quantize']: tool(c)
q = dx.onnx_summary('onnx_qdq', path('model')); note('onnx_qdq')
print(f"\n{q['file']}: {q['MB']} MB (FP32: {fp32['MB']} MB), {q['nodes']} nodes")
print(f"{q['activation_quantizers']} activation tensors quantized per tensor; {q['int8_weight_tensors']} int8 weight tensors, "
      f"{q['per_channel_weight_tensors']} of them per channel; {q['int32_bias_tensors']} int32 bias tensors")
print('QuantizeLinear:', q['ops'].get('QuantizeLinear'), ' DequantizeLinear:', q['ops'].get('DequantizeLinear'))
sb = dx.silu_bound(path('qdq'), path('model')); note('silu_bound')
print(f"\nvalue ranges changed after calibration: {sb['changed']} of {sb['activation_tensors']} activation tensors. First five:")
pd.DataFrame([{'tensor': r['tensor'], 'range before': f"{r['before'][0]:.1f} to {r['before'][1]:.1f}", 'step before': r['before'][2],
               'range after': f"{r['after'][0]:.1f} to {r['after'][1]:.1f}", 'step after': r['after'][2]} for r in sb['rows'][:5]]).set_index('tensor')
""")
md(r"""
**Expected output.** The INT8 file is about a quarter of the FP32 file (3.5 MB instead of 12.7 MB). 66 constant tensors are stored as int8: the weights of all 64 convolutions and two constants of the box arithmetic. 63 convolutions have one scale per output channel; the remaining one, the DFL convolution, has a single output channel. For the second convolution, the step size falls from 0.86 to 0.45 because the range −110 … 109 becomes −6 … 109.
""")

md(r"""
## 3. Compilation with ST Edge AI Core

`stedgeai generate` translates the QDQ model into C code and memory images for the Neural-ART accelerator. The command is the one of `tools/run_variant.sh`:

```bash
cd board-benchmark/variants/<run>          # contains model.onnx
$ST/Utilities/macarm/stedgeai generate -m model.onnx --target stm32n6 \
    --st-neural-art nucleo-O3@../../cfg/neural_art.json \
    --input-data-type uint8 --inputs-ch-position chlast
```

| Argument | Function |
| --- | --- |
| `--target stm32n6` | Code generator and runtime for the STM32N6 with the Neural-ART NPU |
| `--st-neural-art nucleo-O3@cfg/neural_art.json` | Profile `nucleo-O3` from the profile file: compiler options and memory pool file |
| `--input-data-type uint8` | Input as unsigned bytes. The generated scale 1/255 and zero point 0 mean that raw RGB bytes can be passed directly |
| `--inputs-ch-position chlast` | Channel-last input (1 × 256 × 256 × 3) for the channel-first ONNX model |

**Profile `nucleo-O3`** (`board-benchmark/cfg/neural_art.json`). The descriptions follow ST's Neural-ART compiler documentation.

| Option | Function |
| --- | --- |
| `--native-float` | Float operations without quantization information remain float and run on the CPU. Required because the box arithmetic at the end of the head is float |
| `--cache-maintenance` | Generates cache maintenance code for the MCU and NPU caches |
| `--Ocache-opt` | Uses the NPU cache for memory pools marked cacheable (here the external flash with the weights) |
| `--enable-virtual-mem-pools` | Allows the compiler to merge adjacent memory pools |
| `--Os` | Tries to reduce the size of the memory buffers |
| `--optimization 3`, `--Oauto-sched` | Highest optimization level for speed with automatic scheduling of the epochs, as in ST's predefined `allmems--O3` profile |

**Memory pool file** (`board-benchmark/cfg/nucleo.mpool`). It tells the compiler which memories it may use. The four NPU RAMs (AXISRAM3–6, 448 KiB each) hold the activations. The external octal flash on xSPI2 (`octoFlash`, from `0x71000000`) holds the weights. `cpuRAM1` and `flexMEM` have size 0 and stay free for the firmware. The NUCLEO has no external RAM, so `hyperRAM` has size 0 as well. All buffers of the network therefore lie in internal RAM.

The camera application of this repository uses another profile (`Model/user_neuralart_NUCLEO-N657X0-Q.json`): weights at `0x70380000` and the option `--enable-epoch-controller`. The memory pool file of this example places the weights at `0x71000000`. The generated code contains these addresses, so a model compiled for this example is not interchangeable with the application files.
""")
code(r"""
if RUN_ON_BOARD:
    if RUN.exists(): shutil.rmtree(RUN)            # only the folder of this notebook (deploy_<variant>), never a recorded run
    RUN.mkdir(parents=True); shutil.copy(path('model'), RUN / 'model.onnx')
    sh([STEDGEAI, 'generate', '-m', 'model.onnx', '--target', 'stm32n6', '--st-neural-art', f'{PROFILE}@{CODE / "cfg/neural_art.json"}',
        '--input-data-type', 'uint8', '--inputs-ch-position', 'chlast'], cwd=RUN, log=RUN / 'gen.log')
comp = dx.compiler_summary(RUN); note('compiler')
for k in ('tool', 'model_fmt', 'params #', 'macc', 'input 1/1', 'output 1/3', 'output 2/3', 'output 3/3', 'weights (ro)', 'activations (rw)', 'ram (total)'):
    print(f'{k:17s}: {comp.get(k, "")}')
""")
md(r"""
**Expected output.** The summary repeats the tensor interface: a `uint8` input of 1 × 256 × 256 × 3 with scale 1/255 and zero point 0, two float32 box outputs and one int8 score output with its own scale and zero point. The weights shrink from 12.06 MiB in float to 3.06 MiB. Inputs and outputs lie inside the activation buffer (the asterisk), so the total RAM of the network equals the activation size, 632 KiB.

**Generated files** in `<run>/st_ai_output/`:
""")
code(r"""
files = dx.generated_files(RUN); note('files')
pd.DataFrame([{'file': f['file'], 'size': f"{f['bytes'] / 1e6:.2f} MB" if f['bytes'] > 1e5 else (f"{f['bytes']:,} B" if f['bytes'] else '-'), 'purpose': f['purpose']} for f in files]).set_index('file')
""")
md(r"""
Only `network.c` and the memory initializer `network_atonbuf.xSPI2.raw` are needed to run the model with the validation firmware. A camera application additionally includes `stai_network.c` and `stai_network.h`. `network_ecblobs.h` appears only when the epoch controller is enabled. The epoch controller is a unit of the NPU that sequences hardware epochs from a command stream without the CPU. The CPU control time measured in section 6.3 shows what this option could save; it was not measured in this study.
""")

md(r"""
## 4. Reading the generate report

`network_generate_report.txt` describes where the compiler placed weights and activations and how it divided the network into **epochs**. An epoch is a group of operations that runs as one unit: on the NPU (HW), on the Cortex-M55 (SW), or on both (hybrid).

### 4.1 Memory pools
""")
code(r"""
mem = dx.memory_pools(RUN); note('pools')
kib = lambda b: round(b / 1024, 1)
pd.DataFrame([{'pool': p['pool'], 'address range': f"{p['start']} - {p['end']}", 'size KiB': kib(p['size']), 'used KiB': kib(p['used']),
               'weights KiB': kib(p['weights']), 'activations KiB': kib(p['activations'])} for p in mem['pools']]).set_index('pool')
""")
md(r"""
**Reading.** The weights, 3,213,745 bytes, are the only content of the external flash (`octoFlash`) and use 2.7 % of the pool. The activations, 647,168 bytes, use two of the four NPU RAMs: 192 KiB in `npuRAM4` and 440 KiB in `npuRAM5`. The input (192 KiB) and the outputs (126 KiB) are part of these 632 KiB. `npuRAM3`, `npuRAM6` and `cpuRAM2` remain free; about 2.1 MiB of the configured RAM pools are unused.

### 4.2 Epochs
""")
code(r"""
ep = dx.epochs(RUN); note('epochs')
print(f"{ep['total']} epochs: {ep['hw']} on the NPU (HW), {ep['hybrid']} hybrid, {ep['sw']} on the CPU (SW); epoch controller blobs: {ep['ec_blobs']}")
pd.DataFrame(ep['not_hw']).set_index('epoch')
""")
md(r"""
**Reading.** 95 of 107 epochs run entirely on the NPU. The eight software epochs are the end of the YOLOv8 head: the Softmax of the distribution focal loss (DFL) box decoding and the float arithmetic that turns distances into box centre and size. They run on the CPU because they are float (`--native-float`) or not supported by the NPU in this form. The four hybrid epochs (two `DepthToSpace`, one `Concat`, one `Transpose`) combine NPU work with CPU control. Section 6.3 measures what each group costs.
""")

md(r"""
## 5. Flashing the weights and starting the validation firmware

`n6_loader.py` from ST Edge AI Core prepares the board in one call:

1. copies `network.c` into the NPU_Validation project (`$ST/Projects/STM32N6570-DK/Applications/NPU_Validation`, build configuration `N6-Nucleo`),
2. converts `network_atonbuf.xSPI2.raw` into Intel HEX at `0x71000000` with `arm-none-eabi-objcopy`,
3. resets the board and programs the HEX into the external flash with STM32_Programmer_CLI and the loader `MX25UM51245G_STM32N6570-NUCLEO.stldr`, with verification,
4. builds the firmware with `make` and the GNU tools for STM32,
5. loads the firmware into internal RAM through the ST-LINK GDB server and starts it.

**Commands** (the board in development mode, ST-LINK USB connected):

```bash
# once after connecting: connect under reset, otherwise the programmer may not find the processor
STM32_Programmer_CLI -c port=SWD mode=UR ap=1
# from the run folder
python $ST/scripts/N6_scripts/n6_loader.py --config board-benchmark/cfg/config.json \
    --network-file st_ai_output/network.c --build-config N6-Nucleo
```

`cfg/config.json` names the compiler type (`gcc`), the paths of the GNU tools, of the GDB server, of `make` and of STM32_Programmer_CLI.

**Effect on the board.** Only the sectors from `0x71000000` on are erased and programmed (sectors 256–305 for this model). The camera application of this repository lies below that address: bootloader and application at `0x70000000`–`0x7037FFFF`, and its 3.5 MB of model data from `0x70380000` to `0x706D05B0`. It is not touched. An application model larger than 12.5 MB would reach `0x71000000` and be overwritten. The validation firmware runs from internal RAM and is lost at power-off. After the jumpers are set back to flash boot, the board starts the camera application as before.
""")
code(r"""
if RUN_ON_BOARD:
    out = sh([PROGRAMMER, '-c', 'port=SWD', 'mode=UR', 'ap=1'], cwd=RUN, log=RUN / 'connect.log')
    assert 'error' not in out.lower(), 'board does not answer: check JP2, re-plug the USB cable, see section 9'
    sh([sys.executable, ST / 'scripts/N6_scripts/n6_loader.py', '--config', CODE / 'cfg/config.json',
        '--network-file', RUN / 'st_ai_output/network.c', '--build-config', 'N6-Nucleo'], cwd=RUN, log=RUN / 'load.log')
    time.sleep(2)
ld = dx.loader(RUN); note('loader')
if RUN_ON_BOARD: assert ld['started'] and ld['verified'], f'loading failed, see {dx.clean(str(RUN))}/n6_loader.log and section 9'
print(f"board {ld['board']} ({ld['device']}), ST-LINK firmware {ld['stlink_fw']}, STM32CubeProgrammer {ld['programmer']}")
print(f"external flash: {ld['flash_file']}, {ld['flash_size']} at {ld['flash_address']}, sectors {ld['erased_sectors']}, "
      f"download {ld['download_time']}, verify {ld['verify_time']}, verified: {ld['verified']}")
fw = ld.get('firmware_size', {}); reg = ld.get('firmware_region', {})
print(f"firmware: text {fw.get('text', 0):,} B, data {fw.get('data', 0):,} B, bss {fw.get('bss', 0):,} B -> {reg.get('used', 0):,} B "
      f"of {reg.get('size', 0) // 1024} KiB in {reg.get('region', '?')} ({reg.get('percent', 0)} %); started: {ld['started']}")
print('error lines in the log:', [e.split('!')[0][:60] for e in ld['error_lines']] or 'none')
pd.DataFrame(ld['steps']).set_index('time')
""")
md(r"""
**Expected output.** The steps end with `Start operation achieved successfully`, and the flash download is reported as verified. The firmware occupies about 272 KiB of the internal RAM `AXISRAM1`. The lines `Error: Unable to get core ID` and `Cannot connect to access port 1` come from the reset step, which connects in power-down mode. They appear in every successful run of this study; the next step connects in hot-plug mode and succeeds.
""")

md(r"""
## 6. Serial output: inference time, memory and predictions

### 6.1 What the board reports over the serial link

The NPU_Validation firmware talks to the PC through the ST-LINK virtual serial port at 921600 baud with ST's protobuf protocol. On the PC, ST's **AiRunner** (`$ST/scripts/ai_runner`) handles this protocol. `tools/board_run.py` uses it to send the test images in batches of ten and to store the outputs in `board.npz`. For every message AiRunner writes a text line to `ai_runner.log` in the working directory:

| Message | Content |
| --- | --- |
| system information | device ID and clock frequencies of CPU, NPU and buses |
| model information | name, number of epochs, every input and output tensor with shape, type, scale, zero point and address |
| one reply per inference | the output tensors, the CPU cycle count of the inference and its duration in milliseconds |

The firmware measures each inference itself with the cycle counter of the Cortex-M55 (DWT) and sends the value with its reply. Therefore no `printf` has to be added to the firmware: the serial replies already contain time and cycles, and this notebook prints them in readable form. The firmware source (`aiValidation_ATON.c`) also contains plain-text prints of the model name, the number of epochs and the activation size; this notebook does not rely on them.

**Command** (from the run folder, board environment):

```bash
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONPATH=$ST/scripts/ai_runner \
    board-benchmark/.bbvenv/bin/python board-benchmark/tools/board_run.py board.npz 100 256
```
""")
code(r"""
if RUN_ON_BOARD:
    env = dict(os.environ, PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python', PYTHONPATH=str(ST / 'scripts/ai_runner')); env.pop('EVAL', None)
    print(f'sending {N_IMAGES} images, about {N_IMAGES * 5 / 60:.0f} min; no other heavy job on this computer meanwhile')
    sh([BOARD_PYTHON, CODE / 'tools/board_run.py', RUN / 'board.npz', N_IMAGES, SIZE], cwd=RUN, log=RUN / 'run.log', env=env)
ser = dx.serial(RUN); note('serial')
c = ser['config']; mhz = lambda k: f"{int(c[k]) / 1e6:.0f} MHz"
print(f"device {c['dev_id']}: CPU {mhz('mcu_freq')}, NPU {mhz('npu_freq')}, NIC {mhz('nic_freq')}, NoC {mhz('noc_freq')}, NPU cache {c['npu_cache']}")
print(f"runtime: {ser['runtime']}")
print(f"model '{ser['model']['name']}': {ser['model']['n_nodes']} epochs, compiler {ser['model']['runtime_desc']}")
io = [dict(t, kind='input') for t in ser['io']['inputs']] + [dict(t, kind='output') for t in ser['io']['outputs']]
pd.DataFrame([{'tensor': t['name'], 'kind': t['kind'], 'shape': 'x'.join(map(str, t['dims'])),
               'type and size': (ser['io_format'].get(t['name'], {}).get('tensor', 'uint8') + ', ' + f"{ser['io_format'].get(t['name'], {}).get('bytes', t['size']):,} B"),
               'scale': t['scale'], 'zero point': t['zero_point'], 'address': t['address']} for t in io]).set_index('tensor')
""")
md(r"""
**Expected output.** CPU at 800 MHz and NPU at 1 GHz: the firmware runs with overdrive enabled. The tensor table repeats the interface of section 3 as the board sees it. A float output with scale 0 is not quantized. The addresses lie in the NPU RAMs `0x342E0000`–`0x3434FFFF` (`npuRAM5`), consistent with the memory pools of section 4.

### 6.2 Inference time
""")
code(r"""
t = np.array([r['ms'] for r in ser['inferences']]); cyc = np.array([r['cycles'] for r in ser['inferences']]); note('serial')
f_cpu = int(c['mcu_freq'])
print(f"{len(t)} inferences: mean {t.mean():.3f} ms, min {t.min():.3f} ms, max {t.max():.3f} ms, standard deviation {t.std():.3f} ms")
print(f"-> {1000 / t.mean():.1f} inferences per second")
print(f"CPU cycles: mean {cyc.mean():,.0f}; at {f_cpu / 1e6:.0f} MHz this is {cyc.mean() / f_cpu * 1e3:.3f} ms, the same as the reported time")
if ser['host_seconds']:
    print(f"wall time on the PC: {ser['host_seconds']} s for {ser['host_images']} images = {ser['host_seconds'] / ser['host_images']:.2f} s per image (serial transfer)")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8.5, 3.2))
ax.plot(np.arange(len(t)), t, color=nb.BLUE, lw=2, marker='o', ms=3.5)
ax.set_title('Inference time per test image, measured on the board', loc='left', fontsize=11)
ax.set_xlabel('test image (order of transfer)'); ax.set_ylabel('time per inference (ms)')
ax.set_ylim(t.mean() - 0.5, t.mean() + 0.5); ax.yaxis.grid(True, color=nb.GRID, lw=0.6); ax.set_axisbelow(True); nb._style(ax); ax.spines['left'].set_visible(False); plt.show()
""")
md(r"""
**Reading.** One inference takes 27.26 ms with a spread of less than 0.1 ms. The time does not depend on the image content, because the network always executes the same epochs. The cycle count divided by the CPU clock gives the same time, which confirms the measurement. The PC needs about 5 s per image because 192 KiB of input and 126 KiB of output pass through a serial link of 921600 baud. This transfer time belongs to the test setup, not to the inference. A camera application writes the image directly into the input buffer and does not have it.

### 6.3 Time per epoch

`stedgeai validate --mode target` runs the model on the board in a per-layer mode. The firmware then reports the CPU cycles of every epoch in three phases: preparing the epoch, waiting while it runs, and finishing it. AiRunner sums them into three shares: **HW** is the time in which the NPU computes, **SW** the time of software and hybrid epochs on the CPU, and **SW ctrl** the CPU time for programming and finishing hardware epochs. The same run compares the board outputs with those of the model on the PC (section 7).

```bash
bash board-benchmark/tools/validate_target.sh <name> <model.onnx> 10
```

The script compiles and loads the model again and writes `variants/_validate_<name>/validate.log`. In recorded mode the recorded log for `v8n_split_percentile` is used: the same graph with the same 107 epochs (identical epoch table in the report), calibrated without the SiLU bound, so only scales and zero points differ.
""")
code(r"""
if RUN_ON_BOARD:
    sh(['bash', CODE / 'tools/validate_target.sh', f'deploy_{VARIANT}', path('model'), N_VALIDATE], cwd=CODE, log=RUN / 'validate_step.log', timeout=1800)
    assert VAL.exists() and 'Evaluation report' in VAL.read_text(errors='replace'), f'validation did not finish, see {dx.clean(str(VAL.parent))}'
val = dx.validate(VAL) if VAL is not None else None
if val is None:
    print('no per-epoch profile recorded for this variant; run with RUN_ON_BOARD = True')
else:
    note('validate'); print('profiled model:', val['model_file'])
    print(f"{val['samples']} inferences in per-epoch mode: {val['ms_mean']:.3f} ms ({val['ms_min']:.3f} to {val['ms_max']:.3f})")
    print('share of the CPU cycles:', ', '.join(f'{k} {v} %' for k, v in val['share'].items()))
    op = {int(e['epoch'].split('_')[1]): f"{e['operator']} ({e['type']})" for e in ep['not_hw']}
    kind = lambda ty: 'SW epochs (CPU)' if '(SW)' in ty else 'hybrid epochs' if ('HYBRID' in ty or 'extra' in ty) else 'HW epochs (NPU)'
    E = pd.DataFrame([{'epoch': e['name'], 'group': kind(e['type']), 'ms': e['ms'], 'percent': e['percent'],
                       'operator': op.get(int(e['name'].split('_')[1].split()[0]), 'NPU operators')} for e in val['epochs']])
    groups = E.groupby('group').agg(epochs=('ms', 'size'), ms=('ms', 'sum'), percent=('percent', 'sum')).round(2).sort_values('ms', ascending=False)
    display(groups)
    nb.barh({k: r['ms'] for k, r in groups.iterrows()}, 'Time per inference by epoch group', 'ms per inference', fmt='{:.2f}')
    display(E.sort_values('ms', ascending=False).head(8).set_index('epoch'))
""")
md(r"""
**Reading.** The 95 hardware epochs take 20.5 ms, including the CPU time to start and finish each of them. The eight software epochs take 4.6 ms, of which the Softmax alone needs 4.0 ms (15 % of the inference). The four hybrid epochs take 2.1 ms, mostly the `Concat` of the head (1.6 ms). Counted in CPU cycles, the NPU computes during 65.7 % of the inference, software and hybrid epochs use 23.7 %, and 10.7 % are spent on programming and finishing hardware epochs. Two options address these parts: `--expand-softmax` moves the Softmax to the NPU and saved about 3 ms at a cost of 0.7 to 1.1 points mAP50-95 (Notebook 04, section 14); the epoch controller (section 3) would take over the control of hardware epochs but was not measured.

### 6.4 Memory

The NPU_Validation firmware does not report stack or heap use: AiRunner shows the field `used stack/heap` only when the firmware monitors it, and the runtime description above reports `act=False, params=False`. The memory figures therefore come from the compiler report and from the linker output of the firmware build. All buffers of the network have fixed addresses assigned by the compiler; the runtime allocates nothing during inference.
""")
code(r"""
note('pools', 'loader', 'serial')
used = [p for p in mem['pools'] if p['used']]
rows = [{'memory': f"{p['pool']} ({'external flash' if p['start'].startswith('0x7') else 'internal RAM'})", 'content': 'weights' if p['weights'] else 'activations incl. input and outputs',
         'used KiB': kib(p['used']), 'capacity KiB': kib(p['size'])} for p in used]
rows.append({'memory': f"{reg.get('region', 'AXISRAM1')} (internal RAM)", 'content': 'validation firmware: code, data, bss', 'used KiB': kib(reg.get('used', 0)), 'capacity KiB': kib(reg.get('size', 0))})
io_b = {k: v['bytes'] for k, v in ser['io_format'].items()}
display(pd.DataFrame(rows).set_index('memory'))
print(f"weights (flash)            : {mem['weights_bytes']:,} B = {mem['weights_bytes'] / 2**20:.2f} MiB")
print(f"activations (internal RAM) : {mem['activations_bytes']:,} B = {mem['activations_bytes'] / 1024:.0f} KiB, of which input {196608:,} B and outputs {sum(io_b.values()):,} B")
print(f"internal RAM in total      : {(mem['activations_bytes'] + reg.get('used', 0)) / 1024:.0f} KiB (network activations + validation firmware)")
nb.barh({r['memory'].split(' (')[0] + ': ' + r['content'].split(' incl')[0].split(':')[0]: r['used KiB'] for r in rows if 'flash' not in r['memory']},
        'Internal RAM used during inference', 'KiB')
""")
md(r"""
**Reading.** The network needs 3.06 MiB of external flash for its weights and 632 KiB of internal RAM for its activations. With the validation firmware (272 KiB), 904 KiB of internal RAM are in use. The input image occupies 192 KiB of the activation memory; the three outputs 126 KiB.

### 6.5 Predictions

The board returns three tensors per image. The box centre and the box size are float32 values normalized to 0–1. The class scores are int8 with the scale and zero point of the tensor table: score = (q + 128) × 0.003508. On the PC, `score.py` joins the three tensors, scales the boxes to pixels and applies non-maximum suppression (IoU 0.7). The following lines show, for the first test images, what the board measured and what the decoded outputs contain at a score threshold of 0.25, in the form of a serial console log.
""")
code(r"""
NAMES = dx.coco_names()
pred = dx.predictions(RUN / 'board.npz', SHOW, SIZE); note('predictions', 'serial')
imgs, gts = BB / 'work/eval_u8_256.npy', BB / 'work/eval_gt_256.npy'
files = sorted(p.name for p in (BB / 'data/val2017').glob('*.jpg'))[300:300 + N_IMAGES] if (BB / 'data/val2017').exists() else []
fname = lambda i: files[i] if files else f'test image {i}'
for i in SHOW:
    b = pred['images'][str(i)]; r = ser['inferences'][i]
    found = '; '.join(f"{NAMES[int(c)]} {s:.2f} [{x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}]" for x1, y1, x2, y2, s, c in b) or 'nothing above 0.25'
    print(f"[board] image {i:3d}  {fname(i)}  {r['ms']:.3f} ms  {r['cycles']:,} cycles  {len(b)} detections: {found}")
print(f"\nall {pred['n_images']} test images: {pred['detections_total']} detections with score >= 0.25")
if imgs.exists() and gts.exists():
    X = np.load(imgs, mmap_mode='r'); G = np.load(gts, allow_pickle=True)
    dx.draw([np.asarray(X[i]) for i in SHOW], [pred['images'][str(i)] for i in SHOW], [G[i] for i in SHOW], NAMES,
            [f"#{i} {fname(i)}, {ser['inferences'][i]['ms']:.2f} ms" for i in SHOW])
else:
    print('test images not present (fresh clone): the drawing is skipped, the boxes are listed above')
""")
md(r"""
**Reading.** Boxes in pixels of the 256 × 256 input; the grey padding of the letterbox is part of the image. The first four test images are shown without selection, including images where the model misses small or partly hidden objects.
""")

md(r"""
## 7. Prediction quality

`score.py` computes the COCO-style mAP from the board outputs: non-maximum suppression with a score threshold of 0.001, mAP50 at IoU 0.5, mAP50-95 as the mean over IoU 0.50–0.95, and precision and recall at a fixed score of 0.25. The FP32 reference is the same model on the PC with the same 100 images.

```bash
python board-benchmark/tools/score.py <run>/board.npz 256
```
""")
code(r"""
acc = dx.accuracy(RUN / 'board.npz', BB / 'work/eval_gt_256.npy', SIZE); note('accuracy')
ref = json.loads((CODE / 'results/fp32_reference.json').read_text())['results'][f'yolov8n_{SIZE}']
rows = [('INT8 on the board', acc), ('FP32 on the PC (reference)', ref)]
display(pd.DataFrame([{'model': k, 'mAP50-95': round(v['mAP50-95'], 3), 'mAP50': round(v['mAP50'], 3), 'precision@0.25': round(v['P@0.25'], 3),
                       'recall@0.25': round(v['R@0.25'], 3), 'precision at max F1': round(v['P_maxF1'], 3), 'recall at max F1': round(v['R_maxF1'], 3)} for k, v in rows]).set_index('model'))
print(f"loss against FP32: {(ref['mAP50-95'] - acc['mAP50-95']) * 100:.1f} points mAP50-95, {(ref['mAP50'] - acc['mAP50']) * 100:.1f} points mAP50 "
      f"({acc['n_images']} images, {acc.get('dets@0.25', '?')} detections at 0.25)")
if val is not None:
    print('\nboard outputs against the same model on the PC (stedgeai validate, %d images):' % val['samples'])
    outs = ['box centre (Div_1)', 'box size (Sub_1)', 'class scores (Sigmoid)']
    display(pd.DataFrame([{'output': outs[x['output'] - 1], 'cosine similarity': x['cos'], 'L2 relative error': x['l2r'], 'SNR dB': round(x['snr'], 1),
                           'mean abs. error': x['mae']} for x in val['xcross']]).set_index('output'))
""")
md(r"""
**Reading.** On the board the INT8 model reaches 0.275 mAP50-95, 1.3 points below FP32 on the same images. With 100 test images, differences of about one point are not significant (Notebook 04, section 6). Precision at score 0.25 is 0.69 and recall 0.28: COCO images contain many small objects, which a nano model at 256 pixels misses. The board computes almost exactly what ONNX Runtime computes for the same quantized model: the cosine similarity of the outputs is above 0.99 for all three tensors. The INT8 loss therefore comes from the quantization itself, not from the deployment. (In recorded mode this comparison belongs to the Percentile model without the SiLU bound, see section 6.3.)
""")

md(r"""
## 8. Summary of the deployment
""")
code(r"""
summary = [
    ('model', R['label'], 'section 1'),
    ('export format', 'ONNX opset 17, QDQ; int8 weights per channel, int8 activations per tensor, uint8 input', 'sections 1-2'),
    ('compiler', comp['tool'] + f', profile {PROFILE}', 'section 3'),
    ('epochs', f"{ep['total']}: {ep['hw']} NPU, {ep['hybrid']} hybrid, {ep['sw']} CPU", 'generate report'),
    ('inference time', f"{t.mean():.2f} ms mean ({t.min():.2f} to {t.max():.2f}) over {len(t)} images = {1000 / t.mean():.1f} per second", 'board, serial replies'),
    ('clocks', f"CPU {int(c['mcu_freq']) / 1e6:.0f} MHz, NPU {int(c['npu_freq']) / 1e6:.0f} MHz", 'board, serial replies'),
    ('CPU cycles per inference', f"{cyc.mean() / 1e6:.2f} million", 'board, serial replies'),
    ('time shares', ', '.join(f'{k} {v} %' for k, v in val['share'].items()) if val else 'not recorded', 'stedgeai validate'),
    ('weights', f"{mem['weights_bytes'] / 1e6:.2f} MB in external flash (0x71000000)", 'generate report'),
    ('activations', f"{mem['activations_bytes'] / 1024:.0f} KiB in internal NPU RAM, input and outputs included", 'generate report'),
    ('validation firmware', f"{reg.get('used', 0) / 1024:.0f} KiB in {reg.get('region', '?')}", 'linker output'),
    ('mAP50-95 / mAP50', f"{acc['mAP50-95']:.3f} / {acc['mAP50']:.3f} (FP32 on the PC: {ref['mAP50-95']:.3f} / {ref['mAP50']:.3f})", 'board outputs, score.py'),
    ('precision / recall at 0.25', f"{acc['P@0.25']:.2f} / {acc['R@0.25']:.2f}", 'board outputs, score.py'),
    ('board against PC', ('cosine ' + ' / '.join(f"{x['cos']:.4f}" for x in val['xcross'])) if val else 'not recorded', 'stedgeai validate'),
]
note('serial', 'accuracy', 'validate')
display(pd.DataFrame(summary, columns=['quantity', 'value', 'source']).set_index('quantity'))
print('stored copy written:', dx.save())
if RUN_ON_BOARD:
    (RUN / 'deploy_summary.json').write_text(json.dumps({k: v for k, v, _ in summary}, indent=1)); print('summary of the new run:', dx.clean(str(RUN / 'deploy_summary.json')))
""")

md(r"""
## 9. Troubleshooting and limits

| Symptom | Cause | Remedy |
| --- | --- | --- |
| The programmer does not find the processor; `n6_loader.py` stops at the first step | Board not in development mode, or no prior connection under reset | BOOT1/JP2 in position 2 (JP1 in position 1), reset, then `STM32_Programmer_CLI -c port=SWD mode=UR ap=1` |
| `Error: Unable to get core ID` in the loader log, but `Start operation achieved successfully` at the end | Reset step in power-down mode | None needed; the following hot-plug connection works |
| No `/dev/cu.usbmodem*` device, or AiRunner cannot connect | ST-LINK USB not connected, or a terminal program holds the port | Re-plug the ST-LINK USB cable; close serial terminals |
| Serial `read timeout` during the test images, afterwards every flash fails with `xSPI2 return code ERROR` or `DEV_USB_COMM_ERR` | ST-LINK hangs. Observed with training or other heavy load on the PC in parallel, once also without | Unplug and re-plug the USB cable, check the connection with `STM32_Programmer_CLI -c port=SWD mode=UR ap=1` (the first step of `tools/restart_after_replug.sh`), then repeat from section 5. Run board jobs alone, never next to a training |
| The ST-LINK stops answering after a change of the baud rate | Serial speeds above 921600 baud hang the ST-LINK V3 | Keep 921600 baud in the firmware (`USE_UART_BAUDRATE`) and in AiRunner. Only a USB re-plug helps |
| `AttributeError: numpy has no attribute fromstring` in AiRunner | ST's AiRunner uses a NumPy function removed in NumPy 2 | `board_run.py` patches it; use the board environment `.bbvenv` |
| Board results of an earlier run disappear | `board_run.py` and `stedgeai validate` both write `ai_runner.log` into their working directory and overwrite it | Each run has its own folder; `validate_target.sh` uses `variants/_validate_<name>/` |
| Different mAP for the same model | Different test images, or calibration images mixed with test images | Use `work/eval_*_256.npy` (val2017 images 300–399) for the board and never for calibration |

**Limits of this example.**

- The model runs inside ST's validation firmware, not inside the camera application. The camera application of this repository contains a post-processor for YOLOv8 segmentation outputs; a detector with three separate output tensors needs its own post-processor and the profile of `Model/user_neuralart_NUCLEO-N657X0-Q.json`. Time and memory of the network itself do not change with the application, but the camera pipeline and the display add their own time.
- 100 test images give a scatter of about ±1 to 2 points mAP50-95. On 4436 PC images this model loses 1.17 points against FP32 (Notebook 04, section 18).
- The example keeps the whole head inside the network, so the validation firmware and `score.py` need no extra decoder. A faster variant cuts the head and decodes on the processor: 20.19 ms for the network plus at most 2.29 ms for decoding and NMS instead of 27.26 ms, at mAP50-95 0.283 (Notebook 04, sections 19 and 20). It is deployed with the same steps; `run_variant.sh` detects the six output tensors and decodes them with `tools/decode_cut.py`.
- The model uses the official COCO weights. A model trained on application data is deployed with the same steps; only the weights file, the calibration images (`CALIB=<prefix>`), the test set (`EVAL=<prefix>`) and the class names change.
- Energy per inference was not measured; this needs a power measurement on the board.
""")

nbj = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python (STM32N6 .venv)", "language": "python", "name": "stm32n6-venv"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nbj["cells"]): c["id"] = uuid.uuid5(uuid.NAMESPACE_OID, f"deploy-cell-{i}").hex[:12]
OUT.write_text(json.dumps(nbj, indent=1, ensure_ascii=False)); print("written", OUT, len(cells), "cells")
