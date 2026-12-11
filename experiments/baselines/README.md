# 同清单基线与工程软件复测

从 A-SPID v2 的 Ch4 内置空气麦构建第二轮固定清单，共 7,140 个互不重叠的 10 秒窗口。按录音日分训练、验证和测试，三者分别覆盖 16、2 和 4 日。汇总程序检查窗口号、父录音、日期和 PCM 哈希均不跨集合，每份逐窗结果均与清单逐项匹配。

## 训练与计分

- A 使用白米正负样本，B 加异粮负样本，C 加异粮正样本，D 同时加入异粮正负样本。神经网络依据同组合 LoRA 的 1,120 步已归档窗口编号逐批训练，每批 8 个窗口。SVM 使用同样实际见过的窗口，按归档抽样次数归一化加权。
- MFCC 使用 16 kHz 单声道信号，25 ms Hann 窗，10 ms 帧移，80 个对数 Mel 频带和 40 个倒谱系数。RBF-SVM 使用逐系数的均值、标准差及双侧一阶差分统计量。MFCC–CNN 包含三个卷积层、全局平均与最大池化、两类线性输出。
- 冻结 BEATs 使用原始 `BEATs_iter3.pt`，对相同的 496 个输出 token 做均值池化，训练一个 1,538 参数线性分类头。LoRA 基线沿用已归档的第二轮结果。
- 神经网络阈值固定为 0.50，SVM 使用零间隔，输出的 sigmoid 间隔仅用于映射与排序。该验证集只含有虫标签，测试集已用于定位研究问题。这次比较按固定阈值回溯分析。白米独立无虫误报率仍缺测。阳性标签是有虫时段弱标签。

## 主结果

D 组主种子 20261130 在同一测试划分上的逐窗计数如下。

| 方法 | 白米有虫响应 | 其他粮样有虫响应 | 玉米片无虫误报 |
| --- | ---: | ---: | ---: |
| MFCC–SVM | 1788/1788 | 71/77 | 6/59 |
| MFCC–CNN | 1788/1788 | 75/77 | 0/59 |
| 冻结 BEATs 与线性头 | 1788/1788 | 76/77 | 0/59 |
| BEATs–LoRA | 1787/1788 | 66/77 | 4/59 |

这 59 个阴性窗口来自同一录音日的一个玉米片父录音。固定阈值下从 C 到 D 添加异粮负样本后，四种方法在该录音上的误报均减少。评价跨录音日误报需要多个独立日期的背景音频。相邻报警窗口以同一父录音内相邻 10 秒为合并条件，以确认无虫的有效监听时长为分母。[事件汇总](results/alarm_events.csv)

[固定划分总表](results/comparison.csv) · [按场次、粮样与虫态汇总](results/by_recording.csv) · [阈值敏感性](results/threshold_sensitivity.csv) · [清单和集间重叠核对](results/verification.json)

增设一个宽带均方根幅度对照。D 组仅在训练样本上按平衡准确率选阈值，低于或等于 −53.64 dBFS 判为阳性。验证白米有虫响应 47/192，测试白米有虫响应 1452/1788，异粮有虫响应 2/77，玉米片误报 0/59。简单幅度可以解释一部分白米响应。仅凭这一实验还无法确定训练模型依赖的具体频段或背景特征。[幅度对照](results/rms_only_diagnostic.csv)

## 软件验证

选取 80 段固定测试窗口，使用 FFmpeg 和 libopus 以 16 kbit/s CBR 编码。16 kHz 单声道的每段 10 秒 S16 PCM 为 320,000 B，Ogg Opus 文件为 20,974 B，解码样本数 80/80 与输入一致。D 组冻结 BEATs 线性头在 4/80 段的分数从阈值 0.50 以上降至以下，均为小麦粒四纹豆象有虫窗口。试验覆盖内存中的音频编解码及本地判读。[Opus 汇总](results/opus_summary.json) · [逐窗复测](results/opus_windows.csv)

将 2023-10-25 的 59 段玉米片、71 段面粉和 336 段湿米确认无虫 PCM 重新送入模型，四法的玉米片判读均逐窗复现。面粉和湿米分别来自同一日的单一父录音。冻结 BEATs 对该面粉误报 0/71，对该湿米误报 231/336。其他方法的对应计数见表。[补充背景摘要](results/supplemental_negative_summary.csv) · [补充背景逐窗预测](results/supplemental_negative_predictions.csv)

采用固定的 48 段录音计时，记录内存内单窗 24 kHz PCM 从重采样到输出活动分数的耗时。SVM 在 CPU 运行，CNN 和两种 BEATs 在 GPU 运行。四法中位数依次为 3.28、4.05、19.53、19.29 ms。设备、样本及 P95 数据见对应文件。[推理计时](results/inference_benchmark.csv) · [运行条件](results/inference_benchmark_environment.json)

## 随机初始化复核

D 组 LoRA 使用相同的 8,960 次训练抽样，在三个随机初始化下复测。白米留出检出为 1787/1788、1788/1788、1788/1788，外粮留出检出为 66/77、65/77、65/77，同一玉米片无虫录音的误报为 4/59、9/59、5/59。种子依次为 20261130、20261201、20261202。最后一个种子用断点分块恢复，保留优化器状态与样本次序。 [各次结果](results/comparison.csv)

## 复现

先按仓库说明准备第二轮 Ch4 音频、滤波器组和原始 BEATs 权重。以下命令从仓库根目录运行，`BEATS_PY` 指向装有 Torch/TorchAudio CUDA 的 Python，`SVM_PY` 指向装有 NumPy 和 scikit-learn 的 Python。`ROUND2` 可指向共享工作区中已缓存的 `output/beats_lora_round2`。编解码还需 `ffmpeg` 的 `libopus` 支持。

```bash
ROUND2=output/beats_lora_round2
BASE=experiments/baselines
CACHE=.cache/baseline_features
OUT="$BASE/results"

"$BEATS_PY" "$BASE/extract_features.py" --round2 "$ROUND2" --cache "$CACHE" --kind beats
"$BEATS_PY" "$BASE/extract_features.py" --round2 "$ROUND2" --cache "$CACHE" --kind mfcc --batch-size 32
"$SVM_PY" "$BASE/fit_baselines.py" --round2 "$ROUND2" --cache "$CACHE" --out "$OUT" --model mfcc_svm
"$BEATS_PY" "$BASE/fit_baselines.py" --round2 "$ROUND2" --cache "$CACHE" --out "$OUT" --model mfcc_cnn
"$BEATS_PY" "$BASE/fit_baselines.py" --round2 "$ROUND2" --cache "$CACHE" --out "$OUT" --model beats_linear
"$BEATS_PY" "$BASE/summarize.py" --round2 "$ROUND2" --out "$OUT"
"$BEATS_PY" "$BASE/codec_eval.py" --round2 "$ROUND2" --out "$OUT"
"$BEATS_PY" "$BASE/rms_diagnostic.py" --round2 "$ROUND2" --out "$OUT"
```

神经网络的随机初始化复测通过 `fit_baselines.py --variants D --seeds 20261201 20261202` 或 `repeat_lora.py --seeds 20261201 20261202` 运行。对 LoRA，可反复执行 `resume_lora.py --seed 20261202 --state .cache/lora_20261202_progress.pt` 至 1,120 步。它每次保存已更新的适配器、优化器及训练进度，`--round2` 和 `--out` 与上述脚本一致。补充阴性与单窗计时使用 `retest_and_benchmark.py`，需要工作区既有的 `score_d_negative_retest.py`、第一轮面粉 PCM 和湿米对照 PCM。

训练、档案核对和软件回放使用本机 WSL Ubuntu。Torch/TorchAudio 2.9.1、CUDA 12.8、NVIDIA GeForce RTX 4080 Laptop GPU、scikit-learn 1.9.0 及 FFmpeg 8.0.1 的实际版本写入相应结果。基础特征、音频和原始模型按 [A-SPID v2](https://www.kaggle.com/datasets/dkadyrov/stored-product-insect-database-spidb-aspids/versions/2) 与 [Microsoft BEATs](https://github.com/microsoft/unilm/tree/master/beats) 的发布来源获取。
