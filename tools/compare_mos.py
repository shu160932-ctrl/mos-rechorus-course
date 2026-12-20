"""Train MoS implementations and optional baselines on the same course splits."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"Grocery_Course": 256, "MovieLens_1M_Course": 512}
DEFAULT_MODELS = ("MoS", "MoSFull")
MODELS = {
    "MoS": ["--num_experts", "5", "--router_dim", "16", "--window_size", "8", "--window_stride", "4"],
    "MoSFull": [
        "--n_experts", "5", "--theme_dim", "16", "--window_size", "8", "--stride", "4",
        "--num_heads", "2", "--top_k", "1", "--warmup_epoch", "1",
        "--expert_warmup_epoch", "1",
    ],
    "SASRec": ["--num_layers", "1", "--num_heads", "2"],
    "ComiRec": ["--K", "2", "--attn_size", "8", "--add_pos", "1"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", choices=MODELS)
    parser.add_argument("--dataset", action="append", choices=DATASETS)
    parser.add_argument("--output", type=Path, default=ROOT / "matched_run")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026, help="Training seed; split and evaluation negatives stay fixed.")
    parser.add_argument("--epochs", type=int, default=3, help="Training budget; MoSFull keeps one epoch for each warm-up.")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.epochs < 1 or ("MoSFull" in (args.model or DEFAULT_MODELS) and args.epochs < 3):
        parser.error("--epochs must be positive, and MoSFull needs at least 3 epochs")

    output = args.output.resolve()
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads), PYTHONUTF8="1")
    for dataset in args.dataset or DATASETS:
        for model in args.model or DEFAULT_MODELS:
            stem = f"{model}__{dataset}__{args.seed}"
            log_path = output / "logs" / f"{stem}.log"
            model_path = output / "models" / f"{stem}.pt"
            if log_path.exists() or model_path.exists():
                parser.error(f"{stem} already exists in {output}; choose a new --output")
            print(f"Running {model} on {dataset}", flush=True)
            subprocess.run(
                [
                    sys.executable, "main.py", "--model_name", model,
                    "--dataset", dataset, "--path", str(ROOT / "data"),
                    "--gpu=", "--random_seed", str(args.seed), "--epoch", str(args.epochs),
                    "--early_stop", "0", "--num_workers", "0",
                    "--batch_size", str(DATASETS[dataset]), "--eval_batch_size", "512",
                    "--history_max", "50", "--emb_size", "32",
                    "--lr", "1e-3", "--l2", "1e-6", "--topk", "5,10",
                    "--metric", "NDCG,HR", "--save_final_results", "0", "--regenerate", "1",
                    "--log_file", str(log_path), "--model_path", str(model_path), *MODELS[model],
                ],
                cwd=ROOT / "src", env=env, check=True,
            )


if __name__ == "__main__":
    main()
