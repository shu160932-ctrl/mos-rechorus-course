"""Choose a rank-fusion weight on validation data and evaluate it on test data."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from helpers.BaseRunner import BaseRunner
from helpers.SeqReader import SeqReader
from models.sequential.MoS import MoS
from models.sequential.MoSFull import MoSFull


DATASETS = ("Grocery_Course", "MovieLens_1M_Course")
MODELS = {
    MoS: ["--num_experts", "5", "--router_dim", "16"],
    MoSFull: ["--n_experts", "5", "--theme_dim", "16", "--num_heads", "2", "--top_k", "1"],
}
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def model_args(model, dataset):
    parser = argparse.ArgumentParser()
    SeqReader.parse_data_args(parser)
    BaseRunner.parse_runner_args(parser)
    model.parse_model_args(parser)
    args = parser.parse_args([
        "--dataset", dataset, "--path", str(ROOT / "data"), "--eval_batch_size", "512",
        "--num_workers", "0", "--history_max", "50", "--emb_size", "32",
        "--topk", "5,10", *MODELS[model],
    ])
    args.device = torch.device("cpu")
    args.train = 0
    args.log_file = ""
    return args


@torch.inference_mode()
def predict(model_type, options, corpus, checkpoint, phase):
    model = model_type(options, corpus).to(options.device)
    model.load_state_dict(torch.load(checkpoint, map_location=options.device, weights_only=True))
    dataset = model_type.Dataset(model, corpus, phase)
    dataset.prepare()
    scores = BaseRunner(options).predict(dataset)
    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite scores in {checkpoint.name} / {phase}")
    return scores


def fused_scores(scores, weight):
    if weight == 0:
        return scores[0]
    if weight == 1:
        return scores[1]
    # The first candidate is positive. Using the maximum rank for ties matches
    # the evaluation convention of ReChorus and does not favor that position.
    lite, full = (rankdata(-s, axis=1, method="max") for s in scores)
    return -((1 - weight) * lite + weight * full)


def metrics(scores):
    return BaseRunner.evaluate_method(scores, [5, 10], ["HR", "NDCG"])


def evaluate(dataset, model_dir):
    options = [model_args(model, dataset) for model in MODELS]
    corpus = SeqReader(options[0])
    checkpoints = [model_dir / f"{model.__name__}__{dataset}__2026.pt" for model in MODELS]

    def scores(phase):
        outputs = [predict(model, args, corpus, path, phase)
                   for model, args, path in zip(MODELS, options, checkpoints)]
        if outputs[0].shape != outputs[1].shape:
            raise ValueError(f"Candidate prediction dimensions differ: {dataset} / {phase}")
        return outputs

    validation = scores("dev")
    dev_scores = {weight: metrics(fused_scores(validation, weight))["NDCG@5"] for weight in WEIGHTS}
    # Ordered weights break ties in favor of a smaller contribution from MoSFull.
    chosen = max(WEIGHTS, key=dev_scores.__getitem__)
    test = scores("test")
    return {
        "selected_full_weight": chosen,
        "validation_NDCG@5": dev_scores,
        "test": {
            "MoS": metrics(test[0]),
            "MoSFull": metrics(test[1]),
            "validation_selected_fusion": metrics(fused_scores(test, chosen)),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "matched_run/models")
    parser.add_argument("--output", type=Path, default=ROOT / "matched_run/fusion_results.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    results = {name: evaluate(name, args.model_dir) for name in DATASETS}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
