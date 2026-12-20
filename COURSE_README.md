# MoS 长序列推荐复现（ReChorus）

本项目在 ReChorus 2.0 中复现论文 *Mixture of Sequence: Theme-Aware Mixture-of-Experts for Long-Sequence Recommendation*，提供轻量版和三阶段版。Amazon Grocery 和 MovieLens-1M 各包含一个课程子集和一套较大规模设置。

## 代码来源

2026 年 12 月 20 日核查时，MoS 论文摘要所列的官方 GitHub 仓库为空，仓库中尚无公开代码。课程版 MoS 依据论文中的方法描述和公式，在 ReChorus 框架中独立实现。轻量版和三阶段版的入口分别为 [MoS.py](./src/models/sequential/MoS.py) 和 [MoSFull.py](./src/models/sequential/MoSFull.py)。[MoS 论文](https://arxiv.org/abs/2604.20858) · [官方仓库](https://github.com/xiaolin-cs/MoS)

## 综合版的两种运行设置

综合版保留 `MoS` 作为课堂快速复跑模型，新增 `MoSFull` 作为组员实现的三阶段模型。命令从综合版根目录执行。使用 Python 3.12，并用 `python -m pip install -r requirements.txt` 安装依赖。如果项目与现有 `.venv` 同级，正文中的 `python` 可以替换为 `..\.venv\Scripts\python.exe`。提交包已经提供两套子集和两套较大规模实验的处理后数据。

从 GitHub 克隆时，可先查看 `results/extended_results.json`。训练和候选审计需要提交包中的处理后数据，日志核对、排名融合和补齐检查还会分别读取包内的原始日志或检查点。可在解压后的完整项目中执行下列命令。

```powershell
python tools/compare_mos.py --output matched_rerun
python tools/verify_evidence.py
```

第一条命令在两个课程子集上对照两种模型，统一数据和三轮训练预算。它写入新指定的输出目录。第二条命令读取提交包中的日志，输出逐次测试指标、三个训练种子的均值与样本标准差。模型数据流与各阶段的日志位置见 [技术详解](./docs/Course_Implementation.md)。

### 补充基线与训练种子

以下命令保留原始 CSV 和 99 个固定负例，只改变训练模型或训练种子。提交包中的原始日志位于 `evidence/extended/seed-*/logs`。输出的新检查点和日志各自写入给定目录。

```powershell
python tools/compare_mos.py --seed 2026 --model SASRec --model ComiRec --output extra-local/seed-2026
python tools/compare_mos.py --seed 2027 --output extra-local/seed-2027
python tools/compare_mos.py --seed 2028 --output extra-local/seed-2028
python tools/compare_mos.py --dataset Grocery_Course --epochs 12 --output extra-local/budget-12
python tools/check_padding.py
python tools/audit_candidates.py
```

补齐检查读取种子 2026 的已交付检查点。分数差阈值为 0.00001，结果同时列出正例名次发生变化的样本数，可对照 `evidence/extended/padding_check.json`。三轮对照在两种 MoS 上使用三个训练种子。SASRec 和 ComiRec 各在两个课程子集上运行一次。Grocery 的 12 轮实验使用同一初始种子，三阶段版前两轮仍分别用于主干和主题预热。完整四项测试指标可在日志和 `results/extended_results.json` 中查阅。

候选审计只读取四套 CSV，输出数据规模、候选长度、重复项，以及正例和目录外物品的检查结果，可对照 `evidence/extended/data_audit.json`。

使用 PyCharm 时，打开综合版根目录，在 Python 运行配置中选择已安装项目依赖的解释器。将 Script path 指向 `tools/compare_mos.py`，Working directory 设为综合版根目录，Parameters 例如填入 `--dataset Grocery_Course --model MoSFull --output pycharm-detailed`。用于快速核对时，可以将 Script path 换为 `tools/verify_evidence.py` 并清空 Parameters。训练日志的 `Test After Training` 表示对应组已完成最终测试。

### 候选排名融合

以下命令使用提交包中的四个同协议检查点复算候选排名融合。脚本先用验证集 NDCG@5 选权重，再在测试集评估选中的方案。报告使用的原始结果见 `matched_run/fusion_results.json`。使用自己刚训练的检查点时，添加 `--model-dir matched_rerun/models`。请为每次运行指定新的输出文件。

```powershell
python tools/evaluate_fusion.py --output matched_rerun/fusion_results.json
```

### 较大规模设置

组员的较大规模设置可以通过下面的命令复跑。A 为 Grocery，B 为 MovieLens-1M，输出位于 `full_run`。`evidence/full/logs` 中的历史日志以 `MoS` 命名，在综合版 CLI 中对应 `MoSFull`。较大规模 MovieLens 采用评分大于等于 4 和按时间切分，与课程子集的用户抽样及留一法不同。

```powershell
python tools/run_full_experiments.py --stream A
python tools/run_full_experiments.py --stream B
```

安装 `matplotlib` 后，会话探索和历史路由分配可以分别用 `python analysis/session_hopping.py` 和 `python analysis/routing_analysis.py` 重画。更换数据集时，路由分析使用 `--dataset MovieLens_1M`。新训练导出的分配可以通过 `--assignments` 指定。

以下原课程指南仍可用于复跑 FPMC、GRU4Rec 和轻量版 MoS。使用新版压缩包时，实际解压目录可以替代示例里的 `ReChorus-master`。

## 目录

- `src/models/sequential/MoS.py`：MoS 的 ReChorus 模型实现。
- `tools/prepare_course_datasets.py`：确定性数据预处理与留一法划分。
- `data/Grocery_Course`、`data/MovieLens_1M_Course`：提交压缩包内的课程规模数据。
- `run_course_experiments.ps1`：两数据集、三模型的一键实验。
- `results/course_results.csv`：本机 CPU 实测结果。
- `report/期末大作业报告-MoS复现.pdf`：提交压缩包内的最终报告。

## 一、准备环境

以下命令使用 Windows PowerShell。从包含 `ReChorus-master` 的上一级目录开始。如果你从提交 ZIP 开始，请把内容解压到名为 `ReChorus-master` 的文件夹。当前工作区已有 `.venv` 和两套预处理数据，可直接进入第二节。

从 GitHub 下载项目后，复跑报告里的实验可以使用提交压缩包内的两个课程数据目录。自行生成时，从 [ReChorus 的 Grocery 数据目录](https://github.com/THUwangcy/ReChorus/tree/master/data/Grocery_and_Gourmet_Food) 获取 `train.csv`、`dev.csv`、`test.csv`，放入 `data/Grocery_and_Gourmet_Food`。下载 [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/) 并解压，再按第 2.3 节执行，把 `--movielens-raw` 指向包含 `ratings.dat` 的目录。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 numpy==2.5.5 pandas==3.1.2 scikit-learn==1.9.1 scipy==1.18.1 tqdm==4.70.1
```

如果没有 `py` 命令，先用 `python --version` 确认 Python 版本，再用 `python -m venv .venv` 创建环境。训练直接调用虚拟环境中的解释器，无需激活环境。若还要生成报告，在同一环境安装 `matplotlib` 和 `reportlab`，然后从项目目录运行 `..\.venv\Scripts\python.exe tools\build_course_report.py`。报告脚本使用 Windows 中文字体。

## 二、运行实验

### 2.1 先用 MoS 跑一轮

从 `ReChorus-master` 的上一级目录执行以下命令。出现 `Test After Training` 即表示读取、训练和测试流程已走通。

```powershell
Set-Location .\ReChorus-master\src
..\..\.venv\Scripts\python.exe main.py --model_name MoS --dataset Grocery_Course --path ../data --gpu= `
  --epoch 1 --early_stop 0 --batch_size 256 --eval_batch_size 512 --num_workers 0 --num_neg 1 `
  --topk 5,10 --metric NDCG,HR --history_max 50 --emb_size 32 --router_dim 16 --num_experts 5 `
  --window_size 8 --window_stride 4 --lr 1e-3 --l2 1e-6 --save_final_results 0 --random_seed 2026 `
  --log_file ../local-run/log/smoke.txt --model_path ../local-run/model/smoke.pt
```

### 2.2 按报告设置复跑六组实验

在项目根目录 `ReChorus-master` 运行一键脚本。每组训练 3 轮，Grocery 的训练批大小为 256，MovieLens-1M 为 512，与报告实测配置一致。两套数据的评测批大小均为 512。

```powershell
.\run_course_experiments.ps1
```

一键脚本使用 ReChorus 的默认 `log/` 和 `model/` 目录。如果希望固定使用 CPU，并把新日志和权重写入 `local-run/`，可在 `ReChorus-master/src` 中执行以下命令。

```powershell
$python = '..\..\.venv\Scripts\python.exe'
foreach ($dataset in @('Grocery_Course', 'MovieLens_1M_Course')) {
    $batch = if ($dataset -eq 'Grocery_Course') { 256 } else { 512 }
    $common = @('--path', '../data', '--dataset', $dataset, '--gpu=', '--epoch', '3',
        '--early_stop', '0', '--batch_size', "$batch", '--eval_batch_size', '512',
        '--num_workers', '0', '--num_neg', '1', '--topk', '5,10', '--metric', 'NDCG,HR',
        '--history_max', '50', '--emb_size', '32', '--lr', '0.001',
        '--save_final_results', '0', '--random_seed', '2026')
    foreach ($model in @('FPMC', 'GRU4Rec', 'MoS')) {
        $specific = switch ($model) {
            'FPMC'    { @('--l2', '1e-6') }
            'GRU4Rec' { @('--l2', '1e-5', '--hidden_size', '32') }
            'MoS'     { @('--l2', '1e-6', '--router_dim', '16', '--num_experts', '5',
                          '--window_size', '8', '--window_stride', '4') }
        }
        $name = "$dataset-$model"
        & $python main.py --model_name $model @common @specific `
            --log_file "../local-run/log/$name.txt" --model_path "../local-run/model/$name.pt"
        if ($LASTEXITCODE -ne 0) { throw "Training failed: $name" }
    }
}
```

### 2.3 重新预处理数据

只有在更换用户抽样、检查数据划分或缺少预处理文件时才需要此步骤。在 `ReChorus-master` 目录运行，原始目录里需有 MovieLens 的 `ratings.dat`。脚本会重写两个课程数据目录的 `train.csv`、`dev.csv`、`test.csv`。

```powershell
..\.venv\Scripts\python.exe tools\prepare_course_datasets.py `
  --movielens-raw ..\DATA___MovieLens___1M-master --users 600 --negatives 99 --seed 2026
```

Grocery 继承 ReChorus 原有数据划分，抽取 600 位用户并重新生成候选负例，负例数量沿用原数据。MovieLens 随机抽取 600 位用户，把每条评分当作一次交互，按时间留出最后一次作测试、倒数第二次作验证。`--negatives` 控制 MovieLens 的评测负例数量。两个子集的验证和测试文件均为每条正例保存 99 个未交互候选。重建数据后的首次训练请加 `--regenerate 1`，使 ReChorus 根据新 CSV 刷新读取缓存。

## 三、按调用顺序读代码

| 文件 | 建议先看哪里 | 作用 |
| --- | --- | --- |
| `src/main.py` | `main()` | 根据模型名创建 Reader、Dataset 和 Runner，启动训练和评测 |
| `src/helpers/SeqReader.py` | `_append_his_info()` | 为每个用户建立按时间排序的历史，记录每条交互的位置 |
| `src/models/BaseModel.py` | `SequentialModel.Dataset._get_feed_dict()` | 按位置切出目标之前的历史，保留最近 50 条，整理候选与历史长度 |
| `src/models/sequential/MoS.py` | `forward()`、`_route()` | 建立三个分支并计算每个候选的排序分数 |
| `src/helpers/BaseRunner.py` | `fit()`、`evaluate_method()` | 用 BPR 训练，在验证集上选权重，并计算测试指标 |

### MoS 前向传播

1. **输入与嵌入。** `history_items` 的形状为 `[B, L]`，`item_id` 为 `[B, C]`，`lengths` 记录每个样本的有效历史长度。(B) 是批大小，(L) 是当前批次填充后的历史长度，(C) 是候选数。课程配置下训练时每个样本使用 1 个正例和 1 个负例，验证和测试时共 100 个候选。
2. **全局分支。** 对每个样本的有效历史执行 GRU，取最后一个隐藏状态作为整体偏好的表示。
3. **物品分支。** `_route()` 把每个有效历史物品投影到主题空间，用余弦相似度选一个主题。每个专家对分到的物品向量取掩码平均，再做线性变换和 `tanh`。最后一次有效交互的主题分数经过 softmax，作为汇总全部专家输出的权重。因此，历史分派是 top-1，输出汇总使用全部专家的权重。
4. **窗口分支。** `_windows()` 用长度 8、步长 4 构造窗口，对窗口内的有效向量取平均。窗口使用独立路由器和码本。当前实现用批次最后一个窗口位置生成汇总权重。较短的样本在该位置可能只剩填充，这会使窗口分支受同批样本长度影响。
5. **融合与打分。** 用 0.50、0.25、0.25 分别加权全局、物品、窗口表示，再与各候选的嵌入做点积，返回形状为 `[B, C]` 的 `prediction`。训练时 `_ema_update()` 用分配给各主题的有效向量更新两个码本。验证和测试时码本保持固定。

对照阅读时，FPMC 用用户偏好和最近一个历史物品为候选打分，GRU4Rec 用单个 GRU 编码历史。课程版 MoS 使用随机初始化码本、掩码均值专家和单阶段联合训练。这些工程简化与原论文的聚类初始化、独立序列专家和三阶段训练有差异。

## 四、核对输出

- `Best Iter(dev)` 给出验证集 NDCG@5 最优的轮次。`Test After Training` 给出该轮模型在测试集的结果。默认日志中的 `Test Before Training` 对应训练前的初始模型。
- HR@5 统计正例排进前 5 的比例。`0.0833` 在 600 条测试样本中约对应 50 次命中。NDCG@5 还考虑命中位置，排第 1 的贡献高于排第 5。
- `results/course_results.csv` 保存原始实验汇总。复跑时，用 `Get-ChildItem ../local-run/log/*.txt | Select-String 'Test After Training'` 查看本次结果。框架会输出日志与检查点，汇总表需要单独整理。
- Grocery 的 MoS 在 HR@5、NDCG@5、HR@10 上略高于 GRU4Rec。MovieLens-1M 的 FPMC 四项指标最高。每组只使用一个随机种子，微小差距需要多次运行验证。

如果遇到路径错误，先用 `Get-Location` 确认训练命令在 `src` 中执行。如果显存或内存不足，可先把训练和评测批大小减半，同时在记录中注明配置变化。

## 提交前检查

1. 把本目录推送至 GitHub 或 Gitee。
2. 将仓库 URL 填入报告封面预留位置。
3. 填写小组编号、姓名和分工。
4. 按“期末作业-小组编号(1)-张三-李四.zip”重命名最终压缩包。

## 主要引用

Lin et al. *Mixture of Sequence*, WWW 2026；Wang et al. *ReChorus*, 软件学报 2022；Rendle et al. *FPMC*, WWW 2010；Hidasi et al. *GRU4Rec*, ICLR 2016。
