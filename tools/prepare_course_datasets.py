"""Prepare deterministic course-sized ReChorus datasets from public data."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd


def _write_triplet(out_dir: Path, train: pd.DataFrame, dev: pd.DataFrame, test: pd.DataFrame) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in (("train", train), ("dev", dev), ("test", test)):
        frame.sort_values(["user_id", "time"]).to_csv(out_dir / f"{name}.csv", sep="\t", index=False)


def prepare_grocery(repo: Path, users: int, seed: int) -> None:
    src = repo / "data" / "Grocery_and_Gourmet_Food"
    frames = {name: pd.read_csv(src / f"{name}.csv", sep="\t") for name in ("train", "dev", "test")}
    valid = sorted(set(frames["train"].user_id) & set(frames["dev"].user_id) & set(frames["test"].user_id))
    rng = np.random.default_rng(seed)
    chosen = set(rng.choice(valid, size=min(users, len(valid)), replace=False).tolist())
    subset = {name: frame[frame.user_id.isin(chosen)].copy() for name, frame in frames.items()}
    # Original negatives may point to items that disappear after user sampling.
    all_items = np.sort(pd.concat([subset[name]["item_id"] for name in subset]).unique())
    clicked = {
        int(uid): set(group.item_id.astype(int))
        for uid, group in pd.concat([subset[name][["user_id", "item_id"]] for name in subset]).groupby("user_id")
    }
    for phase, offset in (("dev", 1), ("test", 2)):
        phase_rng = np.random.default_rng(seed + offset)
        count = len(ast.literal_eval(str(subset[phase].iloc[0]["neg_items"])))
        subset[phase]["neg_items"] = [
            str(_negative_samples(phase_rng, all_items, clicked[int(uid)], count))
            for uid in subset[phase].user_id
        ]
    _write_triplet(repo / "data" / "Grocery_Course", subset["train"], subset["dev"], subset["test"])


def _negative_samples(rng: np.random.Generator, items: np.ndarray, clicked: set[int], count: int) -> list[int]:
    pool = np.setdiff1d(items, np.fromiter(clicked, dtype=np.int64), assume_unique=False)
    if len(pool) < count:
        raise ValueError("Not enough unclicked items for negative sampling")
    return rng.choice(pool, size=count, replace=False).astype(int).tolist()


def prepare_movielens(repo: Path, raw_dir: Path, users: int, negatives: int, seed: int) -> None:
    ratings = pd.read_csv(
        raw_dir / "ratings.dat", sep="::", engine="python",
        names=["user_id", "item_id", "rating", "time"], encoding="latin-1"
    )
    counts = ratings.groupby("user_id").size()
    eligible = counts[counts >= 20].index.to_numpy()
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(eligible, size=min(users, len(eligible)), replace=False))
    ratings = ratings[ratings.user_id.isin(chosen)].sort_values(["user_id", "time"]).copy()

    parts = {"train": [], "dev": [], "test": []}
    all_items = np.sort(ratings.item_id.unique())
    for _, group in ratings.groupby("user_id", sort=True):
        group = group.sort_values("time")
        clicked = set(group.item_id.astype(int))
        train = group.iloc[:-2][["user_id", "item_id", "time"]]
        dev = group.iloc[[-2]][["user_id", "item_id", "time"]].copy()
        test = group.iloc[[-1]][["user_id", "item_id", "time"]].copy()
        dev["neg_items"] = [str(_negative_samples(rng, all_items, clicked, negatives))]
        test["neg_items"] = [str(_negative_samples(rng, all_items, clicked, negatives))]
        parts["train"].append(train)
        parts["dev"].append(dev)
        parts["test"].append(test)

    joined = {name: pd.concat(value, ignore_index=True) for name, value in parts.items()}
    _write_triplet(repo / "data" / "MovieLens_1M_Course", joined["train"], joined["dev"], joined["test"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--movielens-raw", type=Path, required=True)
    parser.add_argument("--users", type=int, default=600)
    parser.add_argument("--negatives", type=int, default=99)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    prepare_grocery(args.repo, args.users, args.seed)
    prepare_movielens(args.repo, args.movielens_raw, args.users, args.negatives, args.seed)
    print("Prepared Grocery_Course and MovieLens_1M_Course")


if __name__ == "__main__":
    main()
