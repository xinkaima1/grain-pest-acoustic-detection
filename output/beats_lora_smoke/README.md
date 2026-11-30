# BEATs LoRA 显存试跑

在 WSL 的独立 Conda 环境 `beats` 中使用六段 A-SPID v2 白米 Ch4 录音。准备脚本按发布日志截取两段确认无虫和四段标注含虫的录音，各 10 秒。模型侧统一重采样为 16 kHz 单声道。含虫来自区间弱标签，这个试验记录训练能否跑通及显存开销。

## 环境

```bash
conda create -n beats python=3.11 pip
conda activate beats
python -m pip install numpy==2.2.6 triton==3.5.1 --index-url https://pypi.org/simple
python -m pip install torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip check
```

按 PyTorch 官方表配对 PyTorch 和 TorchAudio。BEATs 的模型和 Kaldi 滤波器组前端来自微软源码。`checkpoint_source.json` 记录实际取得的 BEATs_iter3 权重来源和校验值。LoRA 的投影位置参考 DCASE 2024 的 BEATs-iter3 实践，本次仅在末两层 Q、V 和输出投影加入秩 8、alpha 16 的 LoRA，再训练一个二分类线性头。 [PyTorch 官方版本表](https://pytorch.org/get-started/previous-versions/#v291) · [微软 BEATs 源码](https://github.com/microsoft/unilm/tree/master/beats) · [DCASE BEATs-LoRA §2.3](https://dcase.community/documents/challenge2024/technical_reports/DCASE2024_Jiang_109_t2.pdf)

本次在线安装遇到 TLS 断连。使用 `.download_cuda_wheels.py` 分别下载并核验官方 CUDA 与 PyPI wheel，再在 WSL 的 `beats` 环境中以 `python -m pip install --no-index --find-links .wheelhouse torch==2.9.1+cu128 torchaudio==2.9.1+cu128` 离线安装。`pip check` 已通过。

## 复跑

在 WSL 中进入此报告所在目录，确保 `conda activate beats` 已执行。

```bash
python train_smoke.py --seconds 10 --batch-size 2 --steps 4 --out batch2.json
python train_smoke.py --seconds 10 --batch-size 4 --steps 3 --out batch4.json
```

每次从同一预训练检查点独立开始。JSON 记录每步损失和显存，`.pt` 保存 LoRA 权重与分类头。PyTorch allocated 是张量占用峰值，reserved 是其分配器保留峰值，二者都包含本进程的模型和训练；整卡余量来自间隔约 100 ms 的 nvidia-smi 采样，包含其他程序的占用。

`clips.json` 记录每段音频的 Ch4 原路径、日志区间和截取偏移。若需从发布方重新截取，可运行 `prepare_aspid.py`。 [A-SPID v2](https://www.kaggle.com/datasets/dkadyrov/stored-product-insect-database-spidb-aspids/versions/2)

## 实测结果

GPU 为 RTX 4080 Laptop，整卡报告 12,282 MiB。Python 3.11.18，PyTorch 与 TorchAudio 均为 2.9.1+cu128。BF16 autocast，参数存储 FP32。每批的 10 秒音频经 BEATs 得到 496 个 token。两组均完成训练，更新 14 个 LoRA 或分类头参数张量。可训练参数共 75,266 个，基座冻结参数 90,311,792 个。

| Batch | 步数 | PyTorch 峰值已分配 | PyTorch 峰值预留 | 整卡峰值增加 | 整卡最低剩余 |
|---:|---:|---:|---:|---:|---:|
| 2 | 4 | 608.97 MiB | 700 MiB | 958 MiB | 8,384 MiB |
| 4 | 3 | 807.75 MiB | 962 MiB | 1,213 MiB | 8,129 MiB |

整卡增加以该轮第一次采样的已用量为基准，包含运行时和同期其他进程的变化。这两组已实测配置均有充足显存余量。训练损失仅供核查步骤是否正常，模型精度须用独立数据评价。
