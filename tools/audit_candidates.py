"""Audit the stored splits and candidate lists without rewriting the datasets."""

import ast
import json
from pathlib import Path

import pandas as pd


DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
DATASETS = (
    "Grocery_Course",
    "MovieLens_1M_Course",
    "Grocery_and_Gourmet_Food",
    "MovieLens_1M",
)


def audit(dataset):
    frames = {
        split: pd.read_csv(DATA_ROOT / dataset / f"{split}.csv", sep="\t")
        for split in ("train", "dev", "test")
    }
    fields = ["user_id", "item_id", "time"]
    interactions = pd.concat([frame[fields] for frame in frames.values()], ignore_index=True)
    catalog = set(interactions.item_id)
    seen_users = set(frames["train"].user_id)
    result = {
        "users": int(interactions.user_id.nunique()),
        "observed_items": len(catalog),
        "rows": {split: len(frame) for split, frame in frames.items()},
        "duplicate_interactions": int(interactions.duplicated(fields).sum()),
        "candidates": {},
    }
    for split in ("dev", "test"):
        frame = frames[split]
        checks = {
            "rows_with_length_other_than_99": 0,
            "rows_with_duplicate_negatives": 0,
            "rows_with_positive_in_negatives": 0,
            "rows_with_negative_outside_catalog": 0,
            "rows_with_user_unseen_in_train": int((~frame.user_id.isin(seen_users)).sum()),
        }
        for positive, serialized in zip(frame.item_id, frame.neg_items):
            candidates = ast.literal_eval(serialized)
            unique = set(candidates)
            checks["rows_with_length_other_than_99"] += len(candidates) != 99
            checks["rows_with_duplicate_negatives"] += len(candidates) != len(unique)
            checks["rows_with_positive_in_negatives"] += positive in unique
            checks["rows_with_negative_outside_catalog"] += not unique.issubset(catalog)
        result["candidates"][split] = checks
    return result


if __name__ == "__main__":
    print(json.dumps({dataset: audit(dataset) for dataset in DATASETS}, indent=2))
