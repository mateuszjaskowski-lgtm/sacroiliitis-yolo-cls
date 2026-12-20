"""Check restricted QIMS prediction and Eigen-CAM audit files; print aggregates only.
This script reads no radiographs or weights and does not run inference.
Requires pandas. Usage: python code/check_prediction_audit.py /restricted/results
"""
import argparse
from pathlib import Path
import math
import pandas as pd


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(root):
    training = pd.read_csv(root / "training_summary.csv")
    require(len(training) == 10 and training.run.is_unique, "Unexpected run list")
    reps = {}
    discrepancies = []
    for arch in ("YOLO26x", "DenseNet121"):
        rows = training[training.architecture == arch]
        require(sorted(rows.seed) == [1, 2, 3, 4, 5], "Missing seed")
        reps[arch] = rows.sort_values(["validation_accuracy", "seed"],
                                      ascending=[False, True]).iloc[0].run
        for row in rows.itertuples():
            pred = pd.read_csv(root / row.run / "predictions_val.csv")
            require(len(pred) == 113 and pred.path.is_unique, "Unexpected validation set")
            selected = round(len(pred) * row.validation_accuracy)
            saved = int((pred.prediction == pred.grade).sum())
            if selected != saved:
                discrepancies.append((row.run, selected, saved))
    print("Different validation counts (run, training log, saved predictions):", discrepancies)
    require(discrepancies == [("YOLO26x_seed2", 98, 97)], "Unexpected validation counts")
    require(reps == {"YOLO26x": "YOLO26x_seed1", "DenseNet121": "DenseNet121_seed5"},
            "Unexpected representative runs")
    predictions = {arch: pd.read_csv(root / run / "predictions_test.csv")
                   for arch, run in reps.items()}
    yolo = predictions["YOLO26x"]
    require(len(yolo) == 151 and yolo.path.is_unique, "Unexpected test set")
    paths = set()
    for frame in predictions.values():
        require(frame[["path", "grade"]].equals(yolo[["path", "grade"]]),
                "Different external input order or reference grades")
        paths.update(frame.loc[frame.grade != frame.prediction, "path"])
    require(len(paths) == 49, "Unexpected union of errors")
    for grade in range(5):
        good = yolo[(yolo.grade == grade) & (yolo.grade == yolo.prediction)]
        paths.update(good.sample(n=min(3, len(good)), random_state=1).path)
    require(len(paths) == 61, "Unexpected CAM case count")
    for arch, run in reps.items():
        frame = predictions[arch]
        positions = dict(zip(frame.path, range(len(frame))))
        dense = arch == "DenseNet121"
        batch = 16 if dense else 1
        layer = "net.features.norm5" if dense else "model.10.conv.conv"
        audit = pd.read_csv(root / run / "EigenCAM" / "selection_and_audit.csv")
        require(audit.path.tolist() == sorted(paths), "Unexpected CAM selection or order")
        for a in audit.itertuples():
            pos = positions[a.path]
            before = (pos // batch) * batch
            after = min(before + batch, len(frame))
            expected = (before, after, after - before, pos - before)
            require((a.batch_start, a.batch_end, a.batch_size, a.image_index) == expected,
                    f"{run}: inconsistent batch context")
            row = frame.iloc[pos]
            require(a.layer == layer and row.grade == a.consensus and row.prediction == a.prediction,
                    f"{run}: unexpected layer, reference or prediction")
            for delta in (a.maximum_probability_difference, a.cam_probability_difference):
                require(math.isfinite(delta) and delta == 0, f"{run}: nonzero or invalid stored error")
        print(run, "records:", len(audit), "batch size counts:",
              audit.batch_size.value_counts().to_dict(), "both recorded maximum errors: 0")
    print("Restricted output checks passed. Model inference and CAM generation were not repeated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    verify(parser.parse_args().results)
