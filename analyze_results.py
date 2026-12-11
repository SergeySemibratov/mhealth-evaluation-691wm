"""Recalculate the MHEALTH held-out scores from compact confusion counts."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev


HERE = Path(__file__).resolve().parent
ACTIVITY_IDS = tuple(range(1, 12))
FOLD_WINDOWS = {1: 128, 2: 130, 3: 129, 4: 127, 5: 124}
REPORTS = {
    "baseline_1x1": "larger_budget/baseline",
    "vision": "larger_budget/vision",
    "baseline_3x3": "marker_matched",
}
FIELDS = ("condition", "test_participant", "true_activity_id", "predicted_activity_id", "count")


def macro_f1(counts):
    """Use the same eleven activity classes in every fold."""
    scores = []
    for label in ACTIVITY_IDS:
        correct = counts[label, label]
        support = sum(counts[label, other] for other in ACTIVITY_IDS)
        predicted = sum(counts[other, label] for other in ACTIVITY_IDS)
        scores.append(2 * correct / (support + predicted) if support + predicted else 0)
    return mean(scores)


def read_counts(path):
    folds = {(condition, participant): Counter() for condition in REPORTS for participant in FOLD_WINDOWS}
    with path.open(encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source)
        if rows.fieldnames != list(FIELDS):
            raise ValueError("The counts file does not have the expected columns.")
        for row in rows:
            condition = row["condition"]
            participant, actual, predicted, count = (int(row[field]) for field in FIELDS[1:])
            fold_key, pair = (condition, participant), (actual, predicted)
            if fold_key not in folds or actual not in ACTIVITY_IDS or predicted not in ACTIVITY_IDS:
                raise ValueError(f"Unexpected condition, participant, or activity on row {rows.line_num}.")
            if count < 1 or pair in folds[fold_key]:
                raise ValueError(f"Expected a positive count for a unique pair on row {rows.line_num}.")
            folds[fold_key][pair] = count
    for (condition, participant), counts in folds.items():
        if sum(counts.values()) != FOLD_WINDOWS[participant]:
            raise ValueError(f"Wrong number of windows for {condition}, participant {participant}.")
    return folds


def counts_from_reports(source_dir):
    trusted_windows = {}
    folds = {}
    for condition, directory in REPORTS.items():
        for participant, expected_windows in FOLD_WINDOWS.items():
            path = source_dir / directory / f"fold_{participant:02d}" / "test.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            metrics, selection, predictions = (report[name] for name in ("metrics", "selection", "predictions"))
            if selection["test_subject"] != participant or tuple(metrics["activity_ids"]) != ACTIVITY_IDS:
                raise ValueError(f"Unexpected participant or activity set in {path}.")
            windows = {tuple(row["window_key"]): row["truth"] for row in predictions}
            if len(predictions) != expected_windows or len(windows) != expected_windows:
                raise ValueError(f"Unexpected number of unique windows in {path}.")
            if trusted_windows.setdefault(participant, windows) != windows:
                raise ValueError(f"Test windows or truth labels differ in {path}.")
            counts = Counter((row["truth"], row["prediction"]) for row in predictions)
            if any(actual not in ACTIVITY_IDS or predicted not in ACTIVITY_IDS for actual, predicted in counts):
                raise ValueError(f"Unexpected activity label in {path}.")
            matrix = [[counts[actual, predicted] for predicted in ACTIVITY_IDS] for actual in ACTIVITY_IDS]
            if matrix != metrics["confusion_matrix"] or not math.isclose(macro_f1(counts), metrics["macro_f1"], abs_tol=1e-12):
                raise ValueError(f"Saved matrix or score does not match predictions in {path}.")
            folds[condition, participant] = counts
    return folds


def check_results(folds, results_path):
    with results_path.open(encoding="utf-8", newline="") as source:
        reference = {int(row["test_participant"]): row for row in csv.DictReader(source)}
    if reference.keys() != FOLD_WINDOWS.keys():
        raise ValueError("The results file does not cover all five test participants.")
    for (condition, participant), counts in folds.items():
        score = f"{macro_f1(counts):.4f}"
        if score != reference[participant][f"{condition}_macro_f1"]:
            raise ValueError(f"Score does not match results.csv for {condition}, participant {participant}.")


def write_counts(folds, path):
    with path.open("x", encoding="utf-8", newline="") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(FIELDS)
        for (condition, participant), counts in folds.items():
            for (actual, predicted), count in sorted(counts.items()):
                writer.writerow((condition, participant, actual, predicted, count))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=Path, default=HERE / "confusion_counts.csv")
    parser.add_argument("--source-dir", type=Path, help="Optional upstream report/data directory")
    parser.add_argument("--export-counts", type=Path, help="Create a new CSV from --source-dir")
    args = parser.parse_args()
    if args.export_counts and not args.source_dir:
        parser.error("--export-counts requires --source-dir")

    try:
        if args.source_dir:
            derived = counts_from_reports(args.source_dir)
        if args.export_counts:
            folds = derived
        else:
            folds = read_counts(args.counts)
            if args.source_dir and folds != derived:
                raise ValueError("The counts differ from the upstream predictions.")
        check_results(folds, HERE / "results.csv")
        if args.export_counts:
            write_counts(folds, args.export_counts)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Could not reproduce the results: {error}\n")

    print(f"Verified {len(folds)} held-out evaluations, {sum(FOLD_WINDOWS.values())} windows per condition.")
    for condition in REPORTS:
        scores = [macro_f1(folds[condition, participant]) for participant in FOLD_WINDOWS]
        print(f"{condition:14} mean macro-F1 {mean(scores):.4f}  sample SD {stdev(scores):.4f}")


if __name__ == "__main__":
    main()
