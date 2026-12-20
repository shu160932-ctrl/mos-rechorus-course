"""Compare validation scores for short histories alone and in padded batches."""

import argparse
import json
from pathlib import Path

import torch

from evaluate_fusion import DATASETS, MODELS, ROOT, SeqReader, model_args


SHORT_HISTORY_LIMITS = {"Grocery_Course": 12, "MovieLens_1M_Course": 24}


@torch.inference_mode()
def check(model_type, dataset_name, checkpoint_dir):
    args = model_args(model_type, dataset_name)
    corpus = SeqReader(args)
    model = model_type(args, corpus).to(args.device).eval()
    checkpoint = checkpoint_dir / f"{model_type.__name__}__{dataset_name}__2026.pt"
    model.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True))
    dataset = model.Dataset(model, corpus, "dev")
    dataset.prepare()
    samples = [dataset[index] for index in range(len(dataset))]
    longest = max(samples, key=lambda sample: sample["lengths"])
    limit = SHORT_HISTORY_LIMITS[dataset_name]
    short = [sample for sample in samples if sample["lengths"] <= limit]
    if not short or longest["lengths"] <= limit:
        raise ValueError(f"Need short and long histories in {dataset_name}")

    tolerance = 1e-5
    max_delta = 0.0
    changed_scores = 0
    changed_ranks = 0
    for sample in short:
        solo = model(dataset.collate_batch([sample]))["prediction"][0]
        mixed = model(dataset.collate_batch([sample, longest]))["prediction"][0]
        if not (torch.isfinite(solo).all() and torch.isfinite(mixed).all()):
            raise ValueError(f"Non-finite score in {checkpoint.name}")
        delta = (solo - mixed).abs().max().item()
        max_delta = max(max_delta, delta)
        changed_scores += delta > tolerance
        changed_ranks += (solo >= solo[0]).sum().item() != (mixed >= mixed[0]).sum().item()
    return {
        "short_history_limit": limit,
        "short_histories": len(short),
        "mixed_batch_max_history": int(longest["lengths"]),
        "score_tolerance": tolerance,
        "short_histories_with_score_change": changed_scores,
        "short_histories_with_positive_rank_change": changed_ranks,
        "max_absolute_score_delta": max_delta,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "matched_run/models")
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = {
        dataset: {model.__name__: check(model, dataset, args.model_dir) for model in MODELS}
        for dataset in DATASETS
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
