# 储粮害虫声学活动检测

毕业设计以储粮白米为主要应用场景，通过粮样近场录音判别有无可检测的害虫活动声。训练采用 A-SPID v2 的内部空气麦 Ch4，云端模型使用 BEATs 迭代三预训练权重与 LoRA。虫种和虫态留作实验分析，模型统一输出活动分数。

[学术主页项目介绍](https://xinkaima1.github.io/projects/4_grain_pest_acoustic_detection/)

## 实验目录

| 轮次 | 内容 | 结果 |
|---|---|---|
| 00 | 六段录音的训练与显存试跑 | [试跑说明](output/beats_lora_smoke/README.md) |
| 01 | 白米与其他粮样的正负样本扩充四组对照，含杂拟谷盗和四纹豆象成虫 | [结果](output/beats_lora_comparison/four_group_results/四组微调结果.txt) · [汇总 CSV](output/beats_lora_comparison/four_group_results/comparison.csv) |
| 02 | 移除面粉，合并黄粉虫成虫和幼虫的活动候选，沿用四组对照 | [结果](output/beats_lora_round2/four_group_results/第二轮微调结果.txt) · [逐组汇总](output/beats_lora_round2/four_group_results/comparison.csv) · [两轮同片段对照](output/beats_lora_round2/four_group_results/matched_clip_comparison.csv) |

每轮结果保留各自的清单、配置、逐步日志、逐片段预测及 LoRA 与分类头权重。四组依次使用白米正负样本、加外粮负样本、加外粮正样本、正负样本都加外粮。录音日分组和 0.50 阈值用于跨组对照。

## 补充实验

- [同一划分的四方法对照及工程软件复测](experiments/baselines/README.md)
- [分粮样审计与归档 D 权重的无虫复测](output/beats_lora_round2/material_audit/README.md)
- [本地网关校验、补传与去重](experiments/gateway_replay/README.md)
- [结果汇总与适用条件](docs/实验结果.md)

## 数据口径

训练输入为 10 秒 Ch4 录音，源频率 24 kHz，模型输入 16 kHz。正例来自发布日志里的含虫时段，属于窗口弱标签。负例来自明确无虫区间。按录音日阻断切分，已知同源录音及重复 PCM 不跨集合。当前白米无虫录音只覆盖一个日期，实验将其用于训练。白米测试统计阳性召回，外粮误报按实际测试粮样和日期报告。

项目使用公开数据的文件索引和日志来重建样本。原始录音、滤波器组缓存和预训练大权重按下列来源和校验值获取。 [A-SPID v2](https://www.kaggle.com/datasets/dkadyrov/stored-product-insect-database-spidb-aspids/versions/2) · [微软 BEATs 源码](https://github.com/microsoft/unilm/tree/master/beats)

## 复现

建议使用 Python 3.11、支持 BF16 的 NVIDIA CUDA GPU，以及匹配的 PyTorch / TorchAudio。以下命令在仓库根目录下执行。

```bash
python -m pip install numpy==2.2.6
python -m pip install torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python tools/fetch_beats_checkpoint.py

python output/beats_lora_round2/prepare.py
python output/beats_lora_round2/train.py --out output/beats_lora_round2/reproduced
```

`prepare.py` 使用保存的 v2 文件索引下载参加实验的 Ch4 区间。复跑时使用 `--out` 指定新目录，可以保留已归档结果。模型权重需和同一个 `BEATs_iter3.pt` 一起使用。单轮的具体配置、数据分组和样本数量见相应实验目录。

[项目设计](docs/项目设计.md) · [第一轮复现说明](output/beats_lora_comparison/实验方法与复现.txt) · [第二轮复现说明](output/beats_lora_round2/实验方法与复现.txt) · [备选模型调研](output/beats_lora_comparison/备选模型调研.txt) · [数据集调研](docs/储粮害虫公开声学数据集调研.md)
