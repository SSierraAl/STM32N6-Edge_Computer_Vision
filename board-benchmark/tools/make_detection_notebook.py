"""Writes Notebooks/03_Automated_Object_Detection.ipynb: the architecture comparison on the insect data set IP102.
Every table and chart reads the runs of Notebooks/detection/pipeline.py (helpers in dethelp.py), so re-executing the notebook
shows the current state; a model whose run is missing or still training is marked as pending.
usage: make_detection_notebook.py   (then execute it, from the repository root:
       cd Notebooks && jupyter-execute --inplace 03_Automated_Object_Detection.ipynb)
The runs (detection-runs/) are not in git; set STM32N6_RUNS when they lie elsewhere."""
import json
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Notebooks/03_Automated_Object_Detection.ipynb"
cells = []


def md(t):
    """Append a markdown cell with text t (blank lines at start and end removed)."""
    cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)})


def code(t):
    """Append a code cell with source t, without outputs (execute the notebook to fill them)."""
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)})


def fig(name, takeaway):
    """Append a code cell that shows docs/figures/<name>.png and a markdown cell with its one-sentence takeaway."""
    code(f"dh.figure('{name}')")
    md("**Figure.** " + takeaway)


md("""
# Architecture comparison on IP102

This notebook compares three detector architectures on the insect data set IP102 under identical conditions: the same images, input size, training settings and evaluation. `Notebooks/detection/pipeline.py` trains each model, exports it to FP32 and to full-integer INT8 TFLite and scores both exports on the full test split. The notebook only reads the results of these runs; it trains nothing unless `RUN_TRAINING` is set (section 6).

The runs are stored in `detection-runs/`, which is not part of the repository (set `STM32N6_RUNS` if the folder lies elsewhere). A model whose run is missing or still training is marked as *pending*; executing the notebook again after a run has finished updates every table and chart.

| Section | Content |
|---|---|
| 0 | Question, models, model diagrams and starting weights |
| 1 | Data set: source, annotations, splits, class balance, examples |
| 2 | Preprocessing, evaluation protocol and training settings per model |
| 3 | Learning curves, convergence and overfitting |
| 4 | Accuracy (mAP50, mAP50-95, precision, recall), size, memory and time |
| 5 | Visual examples |
| 6 | How to repeat the runs |
""")
code("""
from pathlib import Path
import sys
root = Path.cwd() if (Path.cwd() / 'board-benchmark').exists() else Path.cwd().parent
sys.path.insert(0, str(root / 'board-benchmark' / 'tools'))
import dethelp as dh

RUN_TRAINING = False  # True: train every model whose run folder is missing (several hours per model on a CPU), see section 6
if RUN_TRAINING:
    dh.train_missing()
dh.overview()
""")

md("""
## 0. Question and models

**Question.** Which architecture gives the best accuracy for its size and speed on IP102 once it is quantized to 8 bit for the STM32N6? Notebook 04 shows how one detector is quantized with as little loss as possible; this notebook compares the architectures that enter that process.

| Model | Backbone | Neck and head | Role in the comparison |
|---|---|---|---|
| YOLOv8n | CSP backbone with C2f blocks and SPPF | FPN + PAN neck, anchor-free Detect head | Reference; the model of the board study in Notebook 04 |
| YOLO11n | C3k2 blocks, SPPF and a C2PSA attention block | FPN + PAN neck, Detect head with a depthwise-separable class branch | Newer YOLO generation with fewer parameters |
| MobileNetV2 + YOLOv8n neck | torchvision MobileNetV2 (inverted residual blocks, ReLU6) and SPPF | Neck and Detect head of YOLOv8n | Classical mobile backbone. Only the backbone differs from YOLOv8n, so the comparison isolates the backbone |

**Why not MobileNetV3-Large.** It was the first MobileNet candidate and is kept only as a reference (`Notebooks/detection/mobilenetv3-large.yaml`, diagram below). Three reasons led to MobileNetV2:

1. Its detector puts the Detect head directly on three backbone outputs without a neck, so a comparison with YOLOv8n would mix the effects of backbone and neck.
2. Its hard-swish activation is a known source of post-training quantization loss. The Neural-ART NPU runs hard-swish in hardware (ST Edge AI Core 4.0.1 lists it as `HardSwitch`), so this is a question of accuracy, not of operator support; MobileNetV2 uses ReLU6, exported as Clip.
3. With Ultralytics' automatic optimizer choice (`optimizer=auto`), the newly initialized head did not learn: for short runs the rule picks AdamW with a learning rate of about 1e-4. The pipeline therefore trains both MobileNet models with AdamW at a learning rate of 0.001.

The two MobileNetV3-Large runs behind reason 3: with `optimizer=auto` the model stays at mAP 0; with AdamW at 0.001 the validation mAP rises from epoch to epoch.
""")
code("dh.mobilenetv3_runs()")

md("""
### Model diagrams

Block diagrams at the input size of this comparison (256 × 256 pixels), drawn from the model definitions by `board-benchmark/tools/make_figures.py`; the full captions are in `docs/figures/captions.md`. The diagrams show the 80-class COCO head; for IP102 only the last layer of each class branch grows to 102 outputs.
""")
fig("fig_arch_yolov8n", "YOLOv8n has 3.16 M parameters and needs 0.70 GMAC per image at 256 px; its head alone accounts for 41 % of the MACs.")
fig("fig_arch_yolo11n", "YOLO11n has 2.62 M parameters and needs 0.52 GMAC per image; C3k2 blocks, the C2PSA attention block and the depthwise-separable class branch make it smaller than YOLOv8n, mainly in the head.")
fig("fig_arch_mobilenetv2_yolo", "MobileNetV2 + YOLOv8n neck has 3.91 M parameters and needs 0.82 GMAC per image; neck and head have the structure of YOLOv8n, so the difference to YOLOv8n comes from the backbone.")
fig("fig_arch_mobilenetv3", "MobileNetV3-Large (reference only) feeds three backbone outputs straight into the Detect head, without a neck that fuses the scales.")

md("""
### Starting weights

The YOLO models start from the official COCO detection checkpoints; only the last layer of each class branch is new, because IP102 has 102 classes instead of 80. The MobileNet model starts from ImageNet classification weights for the backbone, while its neck and head start from random values. The YOLO models therefore begin with a detector that already localizes objects, which the comparison has to keep in mind. The table is read from `Notebooks/detection/pipeline.py`.
""")
code("dh.models_table()")

md("""
## 1. Data set: IP102

**Source.** IP102 (Wu et al., CVPR 2019) is a benchmark of 102 classes of agricultural insect pests ([official repository](https://github.com/xpwu95/IP102)). Its detection part provides boxes in Pascal VOC format and fixed lists of training and test images.

**Annotations.** `Notebooks/detection/prepare_ip102.py` converts the official archives into the YOLO format: one text file per image and one line per box with the class index and the box centre, width and height, all relative to the image size. The official test list stays the test split. About 10 % of the training images of each class (grouped by the class of the first box) become the validation split, chosen with seed 42. Images whose bytes appear in more than one split are removed from all but one.

**Splits.** Training updates the weights, validation selects the best epoch, and the test split is used only for the final scores. INT8 calibration uses 300 images of the training split, so the test images stay unseen.
""")
code("dh.split_table()")
md("""
Most images show a single insect. A few classes have no box at all in the detection part of IP102, so they cannot be learned or scored.

**Class balance.** The number of boxes per class is strongly long-tailed. Rare classes give few training examples and noisy per-class scores, and mAP averages over the classes, so they weigh as much as the frequent ones.
""")
code("dh.class_summary()")
code("dh.class_counts_plot()")
md("""
**Annotated examples.** Six random images per split with their boxes, written by the pipeline before training (seed 42).
""")
code("dh.previews()")

md("""
## 2. Preprocessing and training settings

**Preprocessing.** Every image is scaled to fit 256 × 256 pixels with its aspect ratio kept and padded with grey (value 114), the letterbox used by Ultralytics and by the board. The network input is RGB. The FP32 model takes pixels scaled to 0 to 1; the INT8 TFLite model takes the same values and quantizes them with its own input scale. Training, export, evaluation and the board use the same preprocessing.

**Evaluation protocol.** Every export is scored the same way on the full test split:
""")
code("dh.evaluation_protocol()")
md("""
**Training settings per model.** All models use the same data, input size, batch size, number of epochs, seed and augmentation. The table is read from each model's `training/args.yaml`; the last row is the optimizer that was actually used, taken from the training log.
""")
code("dh.training_settings()")
md("""
**Reading.** The augmentation is the Ultralytics default: mosaic (four images combined into one) for the first 10 epochs and switched off for the last 10 (`close_mosaic`), horizontal flips, colour changes in HSV, translation and scaling. All three models use the same optimizer, AdamW with a learning rate of 0.001 (`pipeline.py --same-optimizer`), so that only the model differs. A first YOLOv8n run with Ultralytics' automatic choice (AdamW at about 1e-4) is kept in `detection-runs/ip102-20epochs` as a reference; on the whole test split the higher learning rate gains 3.4 points mAP50-95 (95 % interval +1.7 to +4.9).
""")

md("""
## 3. Learning curves

Losses on the training split (solid) and on the validation split (dashed), and the validation mAP after each epoch. The three loss terms are those of the Ultralytics detection loss. The dotted vertical line marks the epoch from which mosaic augmentation is switched off; the drop of the training losses there comes from the easier, unmixed images, not from a change in the data.
""")
code("dh.learning_curves()")
code("dh.convergence()")
md("""
**Reading.** A model counts as *not converged* if its validation mAP50-95 still rises by more than half a point over the last three epochs, and shows an *overfitting sign* if its validation class loss rises while its training class loss still falls. All three models reach their best validation value in the last epoch and their validation losses fall until epoch 20, so longer training would probably help, and there is no sign of overfitting. All models get the same 20 epochs: the comparison is made at equal training budget, not at convergence.
""")

md("""
## 4. Accuracy, size, memory and time

**Test results on the PC.** Both exports of every model on the full test split, scored by the pipeline with Ultralytics' matching and COCO-style mAP; precision and recall are Ultralytics' values at the confidence of the best F1 score. The time is the TFLite call on the host CPU including pre- and postprocessing; it ranks the models but is not the time on the board.
""")
code("dh.comparison_table()")
code("dh.parameters()")
code("dh.summary()")
md("""
**On the board.** The table lists the insect models measured in the board study, through the ONNX QDQ path of Notebook 04 (split outputs, 300 IP102 calibration images), one row per calibration method; models without a board measurement are marked. Flash holds the weights and constants, RAM the activations of one inference.
""")
code("dh.board_table()")
md("""
**Comparing the two tables.** The board mAP is computed on 100 evenly sampled IP102 test images with the scorer of the board study (`board-benchmark/tools/score.py`), the table above on the full test split with Ultralytics' metrics. The two give different absolute values for the same model, so only differences inside one table are meaningful. The 100 board images contain only 135 insects of 44 classes, so differences of a few points between the board rows are not confirmed. Flash, RAM and board time do not depend on the test images.

**Whole test split with the board protocol.** To decide the ranking, the same ONNX QDQ files that run on the board were scored on the PC on all 3798 test images (`board-benchmark/tools/ip102_full.py`). The board computes like the PC (Notebook 04), so these numbers stand for the board accuracy. Each row is a paired comparison with a 95 % bootstrap interval; a difference is confirmed if the interval excludes zero.
""")
code("dh.full_test_table()")
md("""
**Reading.** MobileNetV2 with the YOLOv8n neck is the most accurate model, but its lead over YOLOv8n is small (+1.4 points in FP32 and +1.2 with Percentile, both not confirmed; +2.7 with MinMax, confirmed) and it costs about 40 % more time and 3.7 times the activation memory on the board. YOLO11n is confirmed to be less accurate than YOLOv8n in FP32 and with Percentile. With the ONNX QDQ path no model loses more than 1.3 points through INT8, while the INT8 TFLite export of the pipeline costs MobileNetV2 7.8 points (table at the top of this section). YOLOv8n is the best compromise of accuracy, time and memory on the STM32N6.
""")

md("""
## 5. Visual examples

Ground truth (green) and the predictions of each trained model (FP32 checkpoint in PyTorch, confidence at least 0.25, NMS with IoU 0.7) on four test images. The selection rule is fixed: the images are evenly spaced through the test split (positions 0, N/4, N/2 and 3N/4), and because the files are sorted by class they show different classes.
""")
code("dh.examples()")

md("""
## 6. How to repeat the runs

**1. Prepare the data set once.** Put the official IP102 detection files in `detection-runs/ip102-source/` (see `Notebooks/detection/README.md`), then:

```bash
python Notebooks/detection/prepare_ip102.py detection-runs/ip102-source detection-runs/ip102-data
```

**2. Train, export and evaluate each model** with the same settings, one run folder per model. The cell below prints the three commands. Each run writes `run.json`, `dataset-manifest.json` and the preview images, and per model `training/` (with `args.yaml`, `results.csv` and `weights/best.pt`), the FP32 and INT8 TFLite files and `comparison.json`. One model takes several hours on a laptop CPU.

**3. Or let the notebook do it.** Set `RUN_TRAINING = True` in the first code cell; it starts the runs whose folder does not exist yet. By default the notebook only reads.

**4. Regenerate and execute this notebook** from the repository root:

```bash
python board-benchmark/tools/make_detection_notebook.py
cd Notebooks && jupyter-execute --inplace 03_Automated_Object_Detection.ipynb
```
""")
code("""
for m in dh.MODELS:
    print(' '.join(dh.command(m)), end='\\n\\n')
""")

nbj = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python (STM32N6 .venv)", "language": "python", "name": "stm32n6-venv"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
# Stable cell ids (derived from the cell number), so regenerating the notebook gives a small diff.
for i, c in enumerate(nbj["cells"]):
    c["id"] = uuid.uuid5(uuid.NAMESPACE_OID, f"det-cell-{i}").hex[:12]
OUT.write_text(json.dumps(nbj, indent=1, ensure_ascii=False))
print("written", OUT.relative_to(ROOT), len(cells), "cells")
