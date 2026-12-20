$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path (Split-Path -Parent $repo) ".venv\Scripts\python.exe"
$src = Join-Path $repo "src"
Push-Location $src
try {
    $datasets = @("Grocery_Course", "MovieLens_1M_Course")
    foreach ($dataset in $datasets) {
        $batchSize = if ($dataset -eq "Grocery_Course") { "256" } else { "512" }
        $common = @("--path", "../data", "--dataset", $dataset, "--epoch", "3", "--early_stop", "0", "--batch_size", $batchSize, "--eval_batch_size", "512", "--num_workers", "0", "--topk", "5,10", "--metric", "NDCG,HR", "--history_max", "50", "--save_final_results", "0", "--random_seed", "2026")
        & $python main.py --model_name FPMC --emb_size 32 --lr 1e-3 --l2 1e-6 @common
        & $python main.py --model_name GRU4Rec --emb_size 32 --hidden_size 32 --lr 1e-3 --l2 1e-5 @common
        & $python main.py --model_name MoS --emb_size 32 --router_dim 16 --num_experts 5 --window_size 8 --window_stride 4 --lr 1e-3 --l2 1e-6 @common
    }
} finally {
    Pop-Location
}
