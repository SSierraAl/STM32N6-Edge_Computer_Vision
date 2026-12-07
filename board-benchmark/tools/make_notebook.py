"""Writes Notebooks/04_INT8_Board_Benchmark_STM32N6.ipynb: the INT8 study on the STM32N6 in small, documented sections.
Every table and chart reads the numbers in board-benchmark/results, so re-running the notebook shows the current state.
usage: make_notebook.py   (then run the notebook, or: jupyter nbconvert --to notebook --execute --inplace <file>)"""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT/"Notebooks/04_INT8_Board_Benchmark_STM32N6.ipynb"; cells = []
def md(t):
    """Append a markdown cell with text t (blank lines at start and end removed)."""
    cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)})
def code(t):
    """Append a code cell with source t, without outputs (run the notebook to fill them)."""
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)})

md("""
# INT8 on the STM32N6: what costs accuracy and what gets it back

This notebook documents the board study step by step. Each section answers one question and has the same four parts:

- **Why** we looked at it
- **What we built** and where the script is
- **How to repeat it** (the command)
- **Result** as a table read from the result files, followed by the finding in one or two sentences

The notebook does not train or measure anything itself. Measuring on the board takes about ten minutes per variant, so the heavy steps run from the command line and write their numbers to `board-benchmark/results/`. Re-run the notebook to see the current state. A row that says *not measured yet* is still in the board queue.

**Scope.** YOLOv8n with the official COCO weights at 256 × 256 pixels unless a section says otherwise. Target: NUCLEO-N657X0-Q, ST Edge AI Core 4.0.1, all weights and activations in 8 bit so the Neural-ART accelerator runs the model.
""")
code("""
from pathlib import Path
import sys
root = Path.cwd() if (Path.cwd() / 'board-benchmark').exists() else Path.cwd().parent
sys.path.insert(0, str(root / 'board-benchmark' / 'tools'))
import nbhelp as nb
print('board variants with a result:', nb.refresh())
""")

md("""
## 0. Starting point, question and how the work went

**Starting point (Notebook 03).** The first INT8 models from Notebook 03 lost 4.7 points mAP50-95 (YOLOv8n) and 6.7 points (YOLO11n) against FP32. Those models were trained for one epoch only, so the numbers were too noisy to tell where the loss comes from.

**Question of this study.** How do we bring a small detector to the STM32N6 in 8 bit with as little accuracy loss as possible, measured on the board itself and not only on the PC? Every method has to keep the model fully on the Neural-ART accelerator, so time, flash and RAM must stay the same.

**How the work went, in short.**

1. **Clean baseline (1 Dec).** Switched to the official COCO weights and fixed, separate image sets for calibration, PC check and board test. Built the board measurement chain (section 1).
2. **Export path (1 Dec).** TFLite as delivered by Ultralytics against our own ONNX QDQ path. Same result, but ONNX lets us change every value range, so we kept it (sections 2 to 4).
3. **Where does the loss come from? (2 Dec).** Splitting the error showed that the weights cost only 0.45 points and the activations 2.8 points (section 7). This changed the plan: methods that only round weights better (AdaRound, BRECQ, QAT) can win at most 0.45 points, which the later tests confirmed (section 10).
4. **Own ideas aimed at the activations (2 Dec).** SiLU lower bound, decoupled head and Sigmoid lower bound. On the PC they bring the loss from 3.4 down to about 1 point (sections 8 and 9).
5. **Application data (2 Dec).** With insect images for calibration, the insect model loses almost nothing (section 11).
6. **Side questions.** Input size, YOLO11n, Softmax on the NPU, 16 bit, Ultralytics' own ST export, SiLU against ReLU6 (sections 12 to 17).
7. **Board confirmation (3 and 4 Dec).** The PC winners are being measured on the board. Part of this was lost to a board failure (section 21).

The decisions and their reasons are listed in section 20, the dead ends in section 21, the dates in section 22.
""")

md("""
## 1. How we measure

**Why.** Small differences between quantization methods only mean something if every variant sees the same images, the same metric and the same hardware.

**What we built.** One script per step in `board-benchmark/tools/`:

| Step | Script | What it does |
|---|---|---|
| Test and calibration images | `prep_data.py` | COCO val2017, letterboxed. Images 0–299 for calibration, 300–499 for the board test |
| PC check set | `pcval.py` | Images 565–764. Never used for calibration or for choosing settings |
| One board run | `run_variant.sh` | Compiles the model for the NPU, loads it, sends the test images over the serial port, reads back the raw outputs |
| Scoring | `score.py` | Same NMS and COCO-style mAP for PC and board outputs |
| Many runs | `run_chain.sh`, `queue.sh` | Run a list of variants one after the other, repeat a run after a serial timeout |
| Collect numbers | `summarize.py` | Writes everything to `results/*.json` |

**How to repeat it.**

```bash
cd board-benchmark
bash tools/run_variant.sh <name> work/<model file> 100 256
python tools/summarize.py
```

**What the numbers mean.** `mAP50-95` is the main score, from 0 to 1. One *point* is 0.01. `ms per image` is the inference time reported by the board. `CPU steps` counts the parts of the model that fall back to the Cortex-M55 instead of the NPU. Precision and recall are given at a fixed confidence of 0.25 so they can be compared between variants.

**Limits you should keep in mind.** The board test uses 100 images, so differences below about one point are not reliable (section 6). PC numbers use 200 other images. The two sets give different absolute values and must not be mixed.
""")

md("""
## 2. Starting point: the TFLite export

**Why.** This is the path the project used before the study: Ultralytics exports a full-integer TFLite file. Ultralytics 8.3.88 forces one scale per layer for the weights (per-tensor). ST recommends one scale per filter (per-channel).

**What we built.** `build_tflite.py` exports both versions from the same weights. `tflite_types.py` counts the tensor data types to prove the files are really full integer.

**How to repeat it.** `python tools/build_tflite.py ../yolov8n.pt 256 per-channel work/out.tflite` and `python tools/tflite_types.py work/*.tflite`
""")
code("""
nb.board([('v8n_tflite_pertensor', 'TFLite, per-tensor weights (previous path)'),
          ('v8n_tflite_perchannel', 'TFLite, per-channel weights')])
""")
md("""
**Finding.** Both files contain only `int8` and `int32` tensors, so they are truly full integer. Per-channel is 0.4 points better, which is inside the noise of 100 images. The FP32 model reaches the value printed below on the same images, so the previous path loses about 3 points.
""")
code("print('FP32 on the same 100 images (PC):', nb.fp32_ref('yolov8n_256'))")

md("""
## 3. Switching to ONNX QDQ

**Why.** ST documents ONNX QDQ as the format for the STM32N6, and only this path lets us choose the calibration method and change single value ranges. With TFLite the converter decides.

**What we built.** `build_onnx.py` exports FP32 ONNX with a head that outputs normalized boxes. `quant_qdq.py` quantizes with ONNX Runtime in the scheme the NPU needs: 8-bit weights per channel and symmetric, 8-bit activations per tensor and asymmetric.

**How to repeat it.** `python tools/quant_qdq.py work/yolov8n_256_full.onnx work/out.onnx MinMax`
""")
code("""
nb.board([('v8n_tflite_perchannel', 'TFLite, per-channel'),
          ('v8n_qdq_minmax', 'ONNX QDQ, MinMax calibration')])
""")
md("**Finding.** Same accuracy and speed as the best TFLite file. The switch costs nothing and opens every option in the following sections.")

md("""
## 4. What to do with the model output

**Why.** The last tensor of YOLO mixes box coordinates and class scores. In 8 bit both share 256 steps. The literature names this as the largest single source of loss, so we tried four ways to protect it.

**What we built.**

| Variant | Idea |
|---|---|
| Float output | The model stays INT8, only the finished output is converted back to float |
| Split outputs | Boxes and class scores leave the model as separate tensors, each with its own scale |
| Decode in FP32 | The box arithmetic at the end runs in float on the CPU |
| Whole head in FP32 | All head layers run in float on the CPU |

**How to repeat it.** `build_onnx.py` writes `*_full.onnx` and `*_split.onnx`. `quant_qdq.py ... decode_float` and `... head_float` keep parts in float.
""")
code("""
out = nb.board([('v8n_qdq_minmax', 'Joint INT8 output'),
                ('v8n_qdq_minmax_floatout', 'Float output'),
                ('v8n_qdq_split', 'Split outputs'),
                ('v8n_qdq_decodefloat', 'Decode in FP32'),
                ('v8n_qdq_headfloat', 'Whole head in FP32')])
out
""")
code("""
m = nb.measured(out)
nb.barh({k: r['mAP50-95'] for k, r in m.items()}, 'Accuracy on the board (mAP50-95)', 'mAP50-95', fmt='{:.3f}',
        ref=nb.fp32_ref('yolov8n_256'), ref_label='FP32')
nb.barh({k: r['ms per image'] for k, r in m.items()}, 'Time on the board', 'ms per image')
""")
md("""
**Finding.** Split outputs cost no time and no memory and are the base for everything that follows. Float output changes nothing. Float decoding gains about one point but takes almost three times as long and three times the RAM, because float layers run on the CPU. For a real-time application that trade is not worth it.
""")

md("""
## 5. Calibration method

**Why.** Calibration decides the value range of every activation tensor. MinMax takes the smallest and largest value seen, so a single outlier makes all 256 steps coarse. Percentile ignores the most extreme values. Entropy searches the range with the smallest information loss.

**What we built.** `quant_qdq.py` takes the method as an argument. `taac.py` is our own first algorithm: it chooses one of four methods for each tensor separately, guided by a detection loss.

**How to repeat it.** `python tools/quant_qdq.py work/yolov8n_256_split.onnx work/out.onnx Percentile`
""")
code("nb.pc(['fp32', 'minmax', 'entropy', 'taac', 'percentile'])")
code("""
nb.board([('v8n_qdq_split', 'MinMax'), ('v8n_split_entropy', 'Entropy'),
          ('v8n_split_percentile', 'Percentile'), ('v8n_split_taac', 'Own per-tensor selection (TAAC v1)')])
""")
md("""
**Finding.** On the PC, Percentile recovers 1.6 points of the 3.4 that MinMax loses. On the board the order is the same but the gaps are smaller. TAAC v1 kept MinMax for 212 of 238 tensors; it beats MinMax but not plain Percentile on the PC, and is the best on the board. The two test sets disagree about first place, which is what noise of this size looks like.
""")

md("""
## 6. How sure are the differences

**Why.** With 100 test images a difference of half a point can be chance. Before calling a method better we need an interval, not a single number.

**What we built.** `bootstrap.py` draws the test images again and again with replacement and recomputes the difference between two board runs each time. If zero lies inside the 95 % interval, the difference is not confirmed. Separately we repeated the calibration five times with different random images to see how much one method varies with itself.

**How to repeat it.** `python tools/bootstrap.py variants/a/board.npz variants/b/board.npz` or `python tools/summarize.py bootstrap`
""")
code("nb.intervals()")
md("""
**Finding.** Only large effects are confirmed with 100 images. Repeating MinMax calibration with five different sets of 96 images gave 0.284 to 0.295 on the PC, a standard deviation of 0.4 points. Any claim below about one point needs more test images; a run with 500 images is prepared (`work/eval500_*`).
""")

md("""
## 7. Where the loss comes from

**Why.** Before trying more methods we wanted to know what to aim at: the rounding of the weights or the rounding of the activations, and which tensors.

**What we built.** `decompose.py` rebuilds the quantized model in two ways: with only the weights in 8 bit, and with only the activations in 8 bit. Then it quantizes one activation tensor at a time, 239 runs, and measures how far the model output moves away from FP32. That gives a ranking of all tensors.

**How to repeat it.** `python tools/decompose.py work/yolov8n_256_split.onnx work/<qdq model> work/report.json`
""")
code("nb.decomposition('MinMax')")
code("nb.sensitivity('MinMax', top=8)")
code("nb.shares(by='kind')")
code("nb.shares(by='stage')")
md("""
**Finding.** With MinMax almost all of the loss comes from the activations: weights alone cost 0.45 points, activations alone 2.8. The most sensitive tensors are the convolution outputs of the first layers *before* SiLU. Their range reaches about −170 although SiLU turns everything below about −8 into zero, so half of the 256 steps are wasted. That observation led to section 8.

The two right-hand tables compare MinMax with the improved model of section 8. After the improvement no single group stands out any more: the 20 most sensitive of 239 tensors make up only about a third of the error. Methods that repair a few layers cannot gain much from here.
""")

md("""
## 8. SiLU-aware lower bound

**Why.** Section 7 showed wasted range in front of SiLU. A value of −170 and a value of −8 give practically the same SiLU output, so nothing is lost by cutting the range there, and the steps for all useful values become finer.

**What we built.** `silu_clip.py` edits a finished QDQ model. For every convolution output that feeds only SiLU it raises the lower bound to −L and recomputes scale and zero point. The model structure does not change, so time and memory on the board stay the same.

**How to repeat it.** `python tools/silu_clip.py work/in_qdq.onnx work/out_qdq.onnx 6`

**Example from our model**, output of the second convolution: MinMax −169.5 to 176.3, step 1.36. Percentile −109.9 to 109.1, step 0.86. Percentile with lower bound −6: −6 to 109.1, step 0.45.
""")
code("nb.pc(['minmax', 'minmax_silu6', 'percentile', 'percentile_silu6'])")
code("""
nb.board([('v8n_split_percentile', 'Percentile'), ('v8n_split_percentile_silu6', 'Percentile + SiLU lower bound'),
          ('v8n_qdq_split', 'MinMax'), ('v8n_split_minmax_silu6', 'MinMax + SiLU lower bound')])
""")
md("""
**Finding.** On the PC the bound adds 0.8 points to MinMax and 0.4 to Percentile, at no cost. That is at the edge of the noise, so the board rows above decide whether it holds. Sony's toolkit has a related correction for the *output* of SiLU ("shift negative activation"); the STM32N6 already gets that one for free through its asymmetric activations. Ours works on the input side, which asymmetry does not fix.
""")

md("""
## 9. Decoupled head with a Sigmoid-aware lower bound

**Why.** Inside the YOLO head the box values (about −5 to 14) and the class values (down to −45) are joined into one tensor before they are split again. In 8 bit they then share one range. The class values go through Sigmoid afterwards, which maps everything below about −8 to zero, so the same argument as in section 8 applies.

**What we built.** `build_onnx.py ... decoupled` exports a head in which the two branches are never joined. In FP32 the output is identical to the original (difference 0.0). `sig_clip.py` then raises the lower bound of all tensors that only lead to Sigmoid.

**How to repeat it.**

```bash
python tools/build_onnx.py ../yolov8n.pt 256 work/yolov8n_256d decoupled
python tools/quant_qdq.py work/yolov8n_256d_split.onnx work/q.onnx Percentile
python tools/silu_clip.py work/q.onnx work/q_silu.onnx 6
python tools/sig_clip.py work/q_silu.onnx work/q_final.onnx 8
```
""")
code("""
nb.pc(['percentile_silu6', 'd_percentile', 'd_percentile_silu6',
       'd_percentile_silu6_sig10', 'd_percentile_silu6_sig8', 'd_percentile_silu6_sig6'])
""")
code("""
nb.board([('v8n_split_percentile', 'Standard head, Percentile'),
          ('v8n_dsplit_percentile', 'Decoupled head, Percentile'),
          ('v8n_dsplit_percentile_silu6_sig8', 'Decoupled head + SiLU bound + Sigmoid bound −8'),
          ('v8n_dsplit_percentile_silu6_sig6', 'Decoupled head + SiLU bound + Sigmoid bound −6')])
""")
md("""
**Finding.** Best PC result so far: the loss to FP32 shrinks to about one point. Use −8 as the bound. With −6 the cut-off score (0.0025) lies above the score threshold of the evaluation (0.001), so part of that extra gain may come from very low scores that do not matter in practice. Precision and recall at confidence 0.25 are almost the same for all rows.
""")

md("""
## 10. Methods that change the weights

**Why.** The literature offers several ways to adjust the weights so that the model tolerates rounding better. We tested the common ones to see whether they add anything on top of good value ranges.

**What we built.**

| Method | Script | Idea |
|---|---|---|
| Own bias correction | `bias_correct.py` | Shift each layer's bias to cancel the mean error |
| BRECQ | `wopt.py brecq` | Learn for every weight whether to round up or down, block by block |
| QAT, all layers | `wopt.py qat ... all` | Short training with simulated INT8, the FP32 model as teacher, no labels |
| QAT, selected layers | `wopt.py qat ... topk:16:<report>` | Same, but only the 16 most sensitive layers from section 7 may change |
| AMD Quark | `quark_quant.py` | Ready-made AdaRound, AdaQuant, bias correction, cross-layer equalization |

BRECQ and QAT write their result back into the FP32 ONNX file with the weights already on the INT8 grid. Quantization then runs through the same ONNX Runtime path as every other variant, so the ST compiler sees a file of the kind we have already tested.

**How to repeat it.** `python tools/wopt.py brecq ../yolov8n.pt work/yolov8n_256_split.onnx work/out.onnx 250`
""")
code("""
nb.pc(['minmax', 'percentile', 'percentile_silu6', 'bc_own',
       'brecq_minmax', 'brecq_percentile', 'brecq_percentile_silu6',
       'qatall_minmax', 'qatall_percentile', 'qattop16_minmax', 'qattop16_percentile'])
""")
code("nb.pc(['quark_base', 'quark_bc', 'quark_cle', 'quark_adaround', 'quark_adaquant', 'quark_adaquant_silu6'])")
code("""
nb.board([('v8n_split_percentile', 'Percentile, no weight method'),
          ('v8n_split_brecq_percentile_silu6', 'BRECQ + Percentile + SiLU bound'),
          ('v8n_split_qattop16_percentile', 'QAT 16 layers + Percentile'),
          ('v8n_split_quark_adaquant_silu6', 'Quark AdaQuant + SiLU bound')])
""")
md("""
**Finding.** None of the weight methods beats Percentile with the SiLU bound. BRECQ lowers the error inside every block by 6 to 75 % but the mAP does not move. QAT and AdaQuant help when the value ranges are poor (MinMax) and add nothing once the ranges are good. Our own bias correction makes the model worse. This matches section 7: the weights were never the main problem.

Two cautions. Our BRECQ and QAT are simplified versions: BRECQ ignores activation rounding while learning, and the QAT simulation covers only part of the 239 activation tensors. The result says that the simple forms do not help, not that QAT cannot help. And AMD Quark skipped every layer on macOS until we linked its extension under the file name it looks for; the first runs were invalid.
""")

md("""
## 11. Calibration images

**Why.** Value ranges can only be as good as the images they were measured on. Two questions: does it matter *which* images of a data set we take, and does it matter whether they come from the right *domain*?

**What we built.** `calib_select.py` picks 96 of the 300 COCO images by clustering their activation statistics, and repeats MinMax with five random sets of 96. For the domain question, `prep_ip102.py` prepares the insect data set IP102; the insect model (YOLOv8n, 20 epochs, 102 classes) is then calibrated once with COCO images and once with 300 insect images from its own training split.

**How to repeat it.** `CALIB=ip102calib python tools/quant_qdq.py work/ip102v8n_256_split.onnx work/out.onnx Percentile`
""")
code("nb.ip102()")
code("""
nb.board([('ip102_split_coco_minmax', 'Insect model, COCO images, MinMax'),
          ('ip102_split_coco_percentile', 'Insect model, COCO images, Percentile'),
          ('ip102_split_ip102_minmax', 'Insect model, insect images, MinMax'),
          ('ip102_split_ip102_percentile', 'Insect model, insect images, Percentile')])
""")
code("print('Insect model in FP32 on the same 100 images (PC):', nb.fp32_ref('ip102_yolov8n_256'))")
md("""
**Finding.** Which images you pick inside one data set hardly matters: the 96 selected images were no better than the average of random picks. The domain matters a lot: calibrating the insect model with insect images instead of COCO images gains 1.5 to 2.1 points on the PC, the largest effect of any quantization change in this study. Always calibrate with images from the application.
""")

md("""
## 12. Input size

**Why.** Input size is not a quantization setting, but it sets the scale against which all the other gains should be judged.

**What we built.** `build_onnx.py` and `prep_data.py` take the size as an argument; nothing else changes.
""")
code("""
size = nb.board([('v8n_192_qdq_minmax', '192 px'), ('v8n_qdq_minmax', '256 px'), ('v8n_320_qdq_minmax', '320 px')])
size
""")
code("print('FP32 on the same 100 images (PC):', {s: nb.fp32_ref(f'yolov8n_{s}') for s in (192, 256, 320)})")
code("""
m = nb.measured(size)
nb.scatter({k: (r['ms per image'], r['mAP50-95']) for k, r in m.items()}, 'Input size on the board', 'ms per image', 'mAP50-95')
""")
md("""
**Finding.** Going from 256 to 320 pixels gains about 6 points for 6 ms and 215 KiB more RAM. The INT8 loss against FP32 at the same size stays small at every size (1 to 3 points). All quantization improvements together have gained about one point on the board so far. If the application can afford the time, resolution is the cheapest way to more accuracy. One caution: the model was trained at 640 pixels, so part of this gain is simply being closer to the training size.
""")

md("""
## 13. YOLO11n

**Why.** The project also trains YOLO11n. We checked whether the same paths work for it.
""")
code("""
nb.board([('y11n_tflite_pertensor', 'TFLite, per-tensor'), ('y11n_tflite_perchannel', 'TFLite, per-channel'),
          ('y11n_qdq_minmax', 'ONNX QDQ, joint output'), ('y11n_qdq_split', 'ONNX QDQ, split outputs'),
          ('y11n_qdq_decodefloat', 'ONNX QDQ, decode in FP32')])
""")
md("""
**Finding.** Through TFLite, YOLO11n returns practically nothing on the board (mAP 0.001). Through ONNX QDQ it works. The cause of the TFLite failure is not investigated yet. For YOLO11n the QDQ path is therefore required, not optional. At the same size it is slower and less accurate on the board than YOLOv8n, and it loses more through INT8: compare the rows above with the FP32 value printed below.
""")

code("print('YOLO11n in FP32 on the same 100 images (PC):', nb.fp32_ref('yolo11n_256'))")
md("""
## 14. Softmax on the NPU

**Why.** The compiler report showed that the Softmax in the box decoding runs on the CPU. The option `--expand-softmax` rewrites it into operations the NPU can run.

**How to repeat it.** `PROFILE=nucleo-O3-sm bash tools/run_variant.sh <name> <model> 100 256`
""")
code("""
nb.board([('v8n_qdq_split', 'Split outputs, Softmax on the CPU'), ('v8n_qdq_split_expsoftmax', 'Split outputs, Softmax on the NPU'),
          ('v8n_qdq_minmax', 'Joint output, Softmax on the CPU'), ('v8n_qdq_minmax_expsoftmax', 'Joint output, Softmax on the NPU')])
""")
md("**Finding.** About 3 ms faster, but 0.7 to 1.1 points less accurate. It is an option when time matters more than the last point.")

md("""
## 15. 16-bit activations

**Why.** Giving sensitive tensors 16 bit instead of 8 is a standard remedy, and ST lists it for newer tool versions.

**What we built.** `quant_w8a16.py` sets chosen tensors to 16 bit.
""")
code("nb.board([('v8n_qdq_split', '8 bit everywhere'), ('v8n_qdq_split_w8a16box', '16 bit in the box arithmetic')])")
md("""
**Finding.** Not usable with ST Edge AI Core 4.0.1. With 16 bit in front of an activation function the compiler stops (`Assertion 'tqi_in->ContainersBits() <= 8' failed`). With 16 bit only in the box arithmetic it compiles, but the board returns wrong boxes while the class scores are correct, so the mAP is zero. This needs to be repeated with version 4.1.
""")

md("""
## 16. The new Ultralytics export for ST

**Why.** Ultralytics 8.4.216 and later has `format="stedgeai"`, which writes a QDQ model in the ST scheme in one call. We compared it with our own path. It is installed in a separate environment (`.ulvenv`) so the project environment with 8.3.88 stays untouched.

**How to repeat it.** `YOLO('yolov8n.pt').export(format='stedgeai', quantize=8, imgsz=256, data='work/calibds/data.yaml')`
""")
code("nb.pc(['full_minmax', 'ul_stedgeai', 'full_percentile'])")
code("nb.board([('v8n_qdq_minmax', 'Own path, joint output, MinMax'), ('v8n_ul_stedgeai', 'Ultralytics 8.4.225, format=stedgeai')])")
md("**Finding.** The export takes ten seconds and lands between our MinMax and Percentile results for the same joint output. It is a good default, but it offers neither split outputs nor the range changes of sections 8 and 9.")

md("""
## 17. SiLU against ReLU6

**Why.** ReLU6 limits every activation to 0–6 and is easier to quantize than SiLU. The literature reports a smaller INT8 loss but a lower FP32 start. We fine-tune the same pretrained model once with each activation under identical settings and measure both on the board.

**What we built.** `finetune_act.py` (12 epochs, 4500 images, same seed, both start from the official SiLU weights). The training images overlap with the PC check set, so these two models are judged on the board test images only. Both models then go through the same export and quantization as all other variants (`build_onnx.py`, `quant_qdq.py`, split outputs).

**Why only fine-tuning.** Ready-made ReLU6 weights for YOLOv8n could not be found, and a full COCO training is not possible on the laptop. The result is therefore a hint, not a final answer.

**How to repeat it.**

```bash
python tools/finetune_act.py relu6 12
python tools/build_onnx.py work/ft/relu6/weights/last.pt 256 work/ft_relu6_256
python tools/quant_qdq.py work/ft_relu6_256_split.onnx work/ft_relu6_256_split_Percentile_qdq.onnx Percentile "" 256
bash tools/run_chain.sh cfg/chainAct.txt
```

**Result on the PC** (ONNX Runtime, the 100 board test images; loss against FP32 in points in brackets):
""")
code("nb.act_compare()")
md("""
**Finding on the PC.** ReLU6 starts 0.6 points lower in FP32 but loses much less in INT8: 0.5 instead of 2.0 points with Percentile. In INT8 it ends up 0.8 points ahead. On 100 images this is not confirmed: the 95 % interval of the INT8 difference runs from −0.9 to +2.3 points. The SiLU lower bound narrows the gap for SiLU with MinMax but does not close it.

**Limits.** Only 12 epochs on 4500 images. The fine-tuned SiLU model is itself weaker than the official weights (0.279 against 0.288), so neither model is at its best.

**Result on the board:**
""")
code("""
nb.board([('ft_silu_split_percentile', 'Fine-tuned with SiLU, Percentile'), ('ft_relu6_split_percentile', 'Fine-tuned with ReLU6, Percentile'),
          ('ft_silu_split_minmax_silu6', 'Fine-tuned with SiLU, MinMax + SiLU bound'), ('ft_relu6_split_minmax', 'Fine-tuned with ReLU6, MinMax')])
""")
md("**Finding on the board.** Rows that say *not measured yet* are still in the board queue.")

md("""
## 18. All board results in one table
""")
code("nb.all_board()")
md("The chart shows the YOLOv8n variants at 256 pixels that run fully on the NPU path (under 30 ms), sorted by accuracy. The dashed line is FP32 on the same images.")
code("""
t = nb.all_board()
t = t[t.index.str.startswith('v8n_') & ~t.index.str.contains('_192_|_320_') & (t['mAP50-95'] > 0.05) & (t['ms per image'] < 30) & (t['images'] == 100)]
nb.barh(dict(t['mAP50-95']), 'YOLOv8n, 256 px, full INT8: accuracy on the board', 'mAP50-95', fmt='{:.3f}',
        ref=nb.fp32_ref('yolov8n_256'), ref_label='FP32')
""")

md("""
## 19. What we recommend today, and what is open

**Recipe for the best accuracy without extra cost on the board**

1. Export ONNX with the decoupled head and split outputs (section 9).
2. Quantize with Percentile, using calibration images from the application (sections 5 and 11).
3. Apply the SiLU lower bound and the Sigmoid lower bound −8 (sections 8 and 9).
4. If there is time budget left, raise the input size before trying anything else (section 12).

Steps 1 to 3 change only value ranges and the wiring inside the head. Time, flash and RAM on the board stay the same.

**Open points**

| Point | Why it is open |
|---|---|
| Board confirmation of sections 8 and 9 | Queued; the PC gains are at the edge of the noise |
| 500 test images instead of 100 | Prepared, about 40 minutes per variant on the board |
| SiLU against ReLU6 on the board | PC done (section 17), board runs queued |
| Insect model on the board | PC done (section 11), board runs lost on 3 Dec, queued again |
| `stedgeai validate --mode target` | Queued |
| Whole head in FP32 on the board | Failed six times with a serial timeout at about 14 s per image; low priority because FP32 parts are known to be slow |
| 16-bit activations | Needs ST Edge AI Core 4.1 |
| Energy per image | Needs a power meter on the board |
| MobileNetV3 | The FP32 model still scores 0 and needs real training first |
| Why YOLO11n fails through TFLite | Not investigated |

The German lab log with times, decisions and dead ends is in `~/Desktop/Bachelorthesis/05_Verlauf/Verlauf.md`.
""")

md("""
## 20. Decisions and trade-offs

Each row: what was on the table, what we chose and why.

| Topic | Options | Decision | Reason |
|---|---|---|---|
| Test model | 1-epoch models from Notebook 03, or the official COCO weights | Official `yolov8n.pt` and `yolo11n.pt` | The 1-epoch models are too weak and noisy to separate quantization effects |
| Test data | COCO128 with 16 test images, or COCO val2017 | val2017: 300 calibration images, 100 board and 200 PC test images, strictly separate | 16 images scatter by several points |
| Where accuracy is measured | PC or board | Board; only the FP32 reference comes from the PC | The NPU does not compute bit-exactly like the PC; only the board shows that |
| Number of board test images | 200 or 100 | 100 | The serial transfer takes about 5 s per image; 100 images keep one variant at 10 minutes. Price: about 1 to 2 points of scatter (section 6) |
| Serial speed | 921600 or 2764800 baud | 921600 | At 2764800 the ST-Link hung and needed a USB re-plug |
| Head in the ONNX path | Standard export with pixel coordinates, or the TFLite-style head | Coordinates 0 to 1 | Otherwise boxes (0–256) and class scores (0–1) share one scale and the scores are lost |
| Split outputs | Two or three tensors | Three: centre, size, classes | The last Concat in the graph has three inputs; removing exactly that node needs no other graph change |
| FP32 in the head | Output only, decode only, whole head | Measure all three | Output and decode are about compatibility, the whole head is a diagnosis of how much loss comes from the head |
| Calibration images for Percentile and Entropy | 300 or 100 | 100 | These methods keep histograms in memory; the laptop has 8 GB. MinMax uses 300 |
| Compiler profile | Default or optimization 3 | `--optimization 3`, internal RAM only | The Nucleo has no external RAM; the same profile for all variants keeps times comparable |
| 16 bit with ST Edge AI 4.0.1 | Update to 4.1 or try 4.0.1 | Try 4.0.1 | An update in the middle of the series would make all earlier times incomparable |
| Own calibration algorithm (TAAC) | Exhaustive, independent per tensor, or greedy | Greedy in graph order, one pass, target = distance to the FP32 outputs (no labels needed) | Exhaustive search is impossible; greedy respects earlier choices. Ranges from images 1–300, selection on 501–564, test on 301–400, so selection and test never share images |
| Weight methods after the error split | Keep investing in AdaRound/BRECQ/QAT, or focus on activations | Test each once, then focus on activations | Weights cost only 0.45 points (section 7) |
| Sigmoid lower bound | −6 (best PC number) or −8 | −8 | Sigmoid(−6) = 0.0025 lies above the scoring threshold 0.001, so part of the −6 gain may come from tiny scores that do not matter in practice |
| SiLU against ReLU6 | Ready-made weights, full training, short fine-tuning | 12 epochs fine-tuning of both | No ReLU6 weights found; full COCO training not possible on the laptop |
| Board runs and training | In parallel or one after the other | One after the other | With training in parallel, board runs broke off with serial timeouts (2 and 3 Dec) |
""")

md("""
## 21. Dead ends and practical lessons

These cost time and are worth knowing before anyone repeats the study.

| What happened | Cause | Lesson |
|---|---|---|
| First load on the board failed | Board was in flash-boot mode | Development mode: JP1 on 1, JP2 on 2, then connect once with `mode=UR` |
| All loads failed after raising the baud rate | ST-Link V3 hangs above 921600 baud | Stay at 921600; only a USB re-plug helps |
| Own bias correction, all layers at once: mAP 0 | Each following layer corrected the same error again | Correct layer by layer; even then it hurt (0.278 → 0.259) because the corrections grow above 1.0 in late layers |
| AMD Quark AdaRound/AdaQuant gave exactly the baseline | Quark on macOS looks for its extension as `.dylib`, but builds `.so`; every layer was silently skipped | Link the `.so` as `.dylib`; afterwards only AdaQuant helped (+0.7 points) |
| 16 bit before Sigmoid or Softmax | ST Edge AI 4.0.1 stops with `Assertion 'tqi_in->ContainersBits() <= 8' failed` | Needs version 4.1 |
| 16 bit only in the box arithmetic: mAP 0 on the board | The compiler accepts the model but computes the 16-bit part wrongly | 16 bit is not usable with 4.0.1 in any form we tried |
| YOLO11n through TFLite: mAP 0.001 on the board | Not investigated | The ONNX QDQ path works for YOLO11n (0.248) |
| Seven board runs broke off with `read timeout` (2 Dec) | Fine-tuning ran in parallel, the laptop was overloaded (load above 13) | Board runs alone; `run_chain.sh` repeats a run after a timeout and skips finished variants |
| Board queue lost on 3 Dec | Fine-tuning was again started in parallel; after timeouts every flash failed (`xSPI2 return code ERROR`), the ST-Link stopped answering (`DEV_USB_COMM_ERR`) | Same lesson as above, plus: after a USB re-plug, `tools/restart_after_replug.sh` checks the board and re-runs everything open |
| Fine-tuning data overlaps the PC check set | val2017 images 500–4999 include the PC images 565–764 | Judge fine-tuned models on the board test images (300–499) only |
""")

md("""
## 22. Timeline

| Date | Main steps |
|---|---|
| 1 Dec | Notebook 03 evaluated; literature search; board chain set up; first board runs (TFLite, QDQ, Percentile, decode in FP32); 16-bit attempts; own calibration algorithm TAAC; selection of calibration images; own bias correction (fails); Quark installed; fine-tuning SiLU started |
| 2 Dec | Confidence intervals; board series B and C; Softmax on the NPU; full-integer check of the TFLite files; error split into weights and activations; SiLU lower bound; insect model; Ultralytics `stedgeai` export; BRECQ and QAT (no gain); input sizes 192 and 320; YOLO11n; Quark repaired; decoupled head and Sigmoid lower bound (best PC result); this notebook |
| 3 Dec | Restart after a laptop reboot; YOLO11n with decode in FP32 and Percentile + SiLU bound measured on the board; then board failure, queue lost |
| 4 Dec | ReLU6 fine-tuning finished; SiLU against ReLU6 on the PC (section 17); board re-plugged, open board runs restarted |

The full German lab log with times is in the thesis folder (`05_Verlauf/Verlauf.md`), together with the decision table (`Abwaegungen und Entscheidungen.md`) and the to-do list.
""")

nbj = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python (STM32N6 .venv)", "language": "python", "name": "stm32n6-venv"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
import uuid
# Stable cell ids (derived from the cell number), so regenerating the notebook gives a small diff.
for i, c in enumerate(nbj["cells"]): c["id"] = uuid.uuid5(uuid.NAMESPACE_OID, f"cell-{i}").hex[:12]
OUT.write_text(json.dumps(nbj, indent=1, ensure_ascii=False)); print("written", OUT, len(cells), "cells")
