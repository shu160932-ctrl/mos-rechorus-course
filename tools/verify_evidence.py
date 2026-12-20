"""Read final test scores from the original and matched experiment logs."""

import json
from pathlib import Path
import re
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parents[1]
METRICS = ("HR@5", "NDCG@5", "HR@10", "NDCG@10")
PAIRS = (
    ("Grocery_Course", "Grocery_and_Gourmet_Food"),
    ("MovieLens_1M_Course", "MovieLens_1M"),
)
TRAINING_SEEDS = (2026, 2027, 2028)


def summary(path: Path, *, expected_epochs: int | None = None) -> dict:
    # Windows logs may encode local filesystem paths in the system code page.
    log = path.read_text(encoding="utf-8", errors="replace")
    final, = re.findall(r"^Test After Training: \(([^\r\n]+)\)", log, re.M)
    values = dict(re.findall(r"((?:HR|NDCG)@\d+):(\d\.\d{4})", final))
    if set(values) != set(METRICS):
        raise ValueError(f"Incomplete test metrics in {path}")
    best, = re.findall(r"Best Iter\(dev\)=\s*(\d+)", log)
    if expected_epochs is not None:
        epochs = [int(value) for value in re.findall(r"Epoch (\d+)\s+loss=", log)]
        if epochs != list(range(1, expected_epochs + 1)):
            raise ValueError(f"Incomplete {expected_epochs}-epoch run in {path}")
        if path.name.startswith("MoSFull") and not all(
            marker in log for marker in ("initialize theme codebook with k-means", "1 -> 2", "2 -> 3")
        ):
            raise ValueError(f"Missing training stage in {path}")
    return {"best_epoch": int(best), "metrics": {key: values[key] for key in METRICS}}


def extended_results(dataset, original):
    root = ROOT / "evidence/extended"
    baselines = {
        model: summary(root / "seed-2026/logs" / f"{model}__{dataset}__2026.log", expected_epochs=3)
        for model in ("SASRec", "ComiRec")
    }
    models = {}
    for model in ("MoS", "MoSFull"):
        runs = {2026: original[model]}
        for seed in TRAINING_SEEDS[1:]:
            runs[seed] = summary(root / f"seed-{seed}/logs" / f"{model}__{dataset}__{seed}.log", expected_epochs=3)
        aggregate = {}
        for metric in METRICS:
            scores = [float(run["metrics"][metric]) for run in runs.values()]
            aggregate[metric] = {"mean": round(mean(scores), 6), "sample_sd": round(stdev(scores), 6)}
        models[model] = {"runs": runs, "aggregate": aggregate}
    results = {"baselines_seed_2026": baselines, "across_training_seeds": models}
    if dataset == "Grocery_Course":
        results["budget_12_seed_2026"] = {
            model: summary(root / "budget-12/logs" / f"{model}__{dataset}__2026.log", expected_epochs=12)
            for model in models
        }
    return results


def main():
    records = {"course_rerun": {}, "matched": {}, "full_historical": {}, "extended": {}}
    for course, full in PAIRS:
        records["course_rerun"][course] = {}
        for model in ("FPMC", "GRU4Rec", "MoS"):
            log, = (ROOT / "rerun/log" / model).glob(f"{model}__{course}__*.txt")
            records["course_rerun"][course][model] = summary(log)
        records["matched"][course] = {
            model: summary(ROOT/"matched_run/logs"/f"{model}__{course}__2026.log", expected_epochs=3)
            for model in ("MoS", "MoSFull")
        }
        records["extended"][course] = extended_results(course, records["matched"][course])
        variants = ("MoS-noItem", "MoS-noWindow", "MoS-a0.15", "MoS-a0.35") if course == "Grocery_Course" else ()
        records["full_historical"][full] = {
            model: summary(ROOT/"evidence/full/logs"/f"{model}__{full}.log")
            for model in ("GRU4Rec", "ComiRec", "SASRec", "MoS", *variants)
        }
    print(json.dumps(records, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
