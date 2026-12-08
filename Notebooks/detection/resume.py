"""Finish a pipeline run whose training stopped before the last epoch.

Resumes the Ultralytics training of one built-in model from <out>/<model>/training/weights/last.pt. Weights,
optimizer, EMA and epoch counter come from that checkpoint, so the model is trained for the same number of
epochs as in an uninterrupted run. If the training had already finished, only export and evaluation are repeated;
if the run stopped before this model started, it is trained from the beginning with the settings of the run.
Afterwards the model is exported and evaluated exactly like in pipeline.py (same test split, same calibration
images) and added to <out>/comparison.json.

usage: resume.py <out> <model>
example: resume.py detection-runs/ip102-compare yolo11n
"""
import json
import os
import sys
from copy import deepcopy
from pathlib import Path

import pipeline
from model_adapter import TrainingContext


def main(argv):
    """Check the interrupted run, then train, export and evaluate the model and update comparison.json."""
    if len(argv) != 2:
        sys.exit(__doc__)
    output, name = Path(argv[0]).resolve(), argv[1]
    if name not in pipeline.MODELS:
        sys.exit(f"{name}: only built-in models can be resumed ({', '.join(pipeline.MODELS)})")
    last = output / name / "training" / "weights" / "last.pt"
    # Ultralytics must not install missing packages on its own in the middle of a run (as in pipeline.py).
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    arguments = json.loads((output / "run.json").read_text(encoding="utf-8"))["arguments"]
    if arguments.get("same_optimizer"):
        # Only matters for a model that has not started yet; a resumed training keeps the settings stored in last.pt.
        for key, (source, initialization, _) in list(pipeline.MODELS.items()):
            pipeline.MODELS[key] = (source, initialization, pipeline.NEW_HEAD_TRAINING)
    (output / name).mkdir(exist_ok=True)
    names = arguments["classes"]
    # The same records as in the interrupted run: the split is fixed on disk and load_dataset() sorts it.
    splits = pipeline.load_dataset(Path(arguments["dataset"]), names)
    selected = [Path(line) for line in (output / "calibration-images.txt").read_text(encoding="utf-8").splitlines() if line]
    context = TrainingContext(
        output / name, deepcopy(splits["train"]), deepcopy(splits["val"]), tuple(names), tuple(selected),
        arguments["size"], arguments["epochs"], arguments["batch"], arguments["seed"], arguments["device"],
    )
    report_file = output / "comparison.json"
    report = json.loads(report_file.read_text(encoding="utf-8")) if report_file.is_file() else {}
    resumed = last.is_file()  # checked before the training, which writes last.pt itself
    report[name] = pipeline.train_and_compare(
        name, context, output / "dataset.yaml", output / "calibration.yaml", splits["test"], None, resume=True
    )
    if resumed:
        report[name]["resumed_from"] = str(last)
    pipeline.write_json(report_file, report)


if __name__ == "__main__":
    main(sys.argv[1:])
