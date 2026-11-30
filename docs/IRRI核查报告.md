# IRRI 核查报告

核查日期为 2026-11-27。范围为 Rice-Acoustic-Sensor 固定提交 `24ef5c79c0d2de2b8edd314025f56da99d1a9c41`、仓库指向的 Google Drive 及两篇原始论文。核查使用公开清单、论文方法、WAV 文件头及 PCM 内容。正文中的“长 WAV”指 FOSE 候选父文件，“短 WAV”默认指 GitHub 的 `Insect_WAVs.zip`。 [固定提交](https://github.com/cbalingbing/Rice-Acoustic-Sensor/tree/24ef5c79c0d2de2b8edd314025f56da99d1a9c41) · [固定提交的递归文件树](https://api.github.com/repos/cbalingbing/Rice-Acoustic-Sensor/git/trees/24ef5c79c0d2de2b8edd314025f56da99d1a9c41?recursive=1) · [作者网盘](https://drive.google.com/drive/folders/1rmGWnb8g5eKrdi1IxDROI-1bCTETDNC3)

**结论**　CNN 论文明确将试验介质记为稻谷，Food Security 正文只记为米样。GitHub 短包有 **288 个文件**经逆增益逐样本对齐到 **66 个长 WAV**，余 **1,212 个**的父录音未确认。在所核查的仓库、网盘清单和论文方法中，找到 **0 条有作者证据支持的同装配无虫 WAV**。两篇文章为 CC BY 4.0，所核 WAV 发布项的对外再分发授权仍未核实。各数字按文件、网盘条目和真实实验场次分别记录。 [Food Security 方法与许可](https://doi.org/10.1007/s12571-024-01493-6) · [CNN 出版版 PDF](https://cgspace.cgiar.org/bitstreams/5472a0d2-ad48-4ebb-b1a6-0c33d9f65663/download)

## 1 粮样加工状态

| 目录或证据对象 | 结论 | 证据类型与出处 |
|---|---|---|
| `Insect_wav_files_FOSE/{1…24}hbp/`，每目录为 RD、SO、TC 三个长 WAV | 【已核实事实】Food Security 数据可用性声明直接链接 FOSE。§2.3 记试验容器中为 500 g `rice grain`，含水率约 13–14%，放入 20 头成虫。【无法核实】FOSE 72 个 WAV 的加工状态。目录名和文件名给出物种缩写与时段式编号，WAV 只有 `fmt `、`data` 两个块。 | 作者论文 §2.3 与数据可用性声明、固定提交文件树、全量文件头。 [Food Security](https://doi.org/10.1007/s12571-024-01493-6) · [FOSE 目录](https://github.com/cbalingbing/Rice-Acoustic-Sensor/tree/24ef5c79c0d2de2b8edd314025f56da99d1a9c41/Insect_wav_files_FOSE) |
| Google Drive 的 `R_dominica`、`S_oryzae`、`T_castaneum` | 【已核实事实】CNN 出版版 §2.1.1、§2.2.1 明确为 **500 g 稻谷（paddy）**，§2.2.1 记 50 头成虫、样品含水率 12.5%±1，§2.3.1 报告处理后的 WAV 分属三个虫种类别。论文的数据声明指向仓库，仓库 TXT 指向该 Drive。【无法核实】三个目录的逐 WAV 加工状态、样品批次及处理变更记录。 | 作者出版版方法和数据可用性声明、作者链接文件、完整网盘目录。 [CNN 出版版 PDF](https://cgspace.cgiar.org/bitstreams/5472a0d2-ad48-4ebb-b1a6-0c33d9f65663/download) · [仓库网盘指针](https://github.com/cbalingbing/Rice-Acoustic-Sensor/blob/24ef5c79c0d2de2b8edd314025f56da99d1a9c41/Insect_wav_files.txt) |
| `Insect_WAVs.zip` 内三个物种目录 | 【已核实事实】1,500 个短 WAV 均无介质字段，ZIP 无样品清单。1,500 个文件名均能在对应 Drive 目录找到，抽读的 25 个同名 Drive 条目与 ZIP 对应 WAV 的完整文件字节相同，涉及 23 个 ZIP 文件名。【无法核实】其余同名条目是否也逐文件相同，以及 ZIP 的逐文件加工状态。 | ZIP 成员清单、全量 WAV 块检查、Drive 完整条目与抽样逐字节比较。 [短 WAV 包](https://github.com/cbalingbing/Rice-Acoustic-Sensor/blob/24ef5c79c0d2de2b8edd314025f56da99d1a9c41/Insect_WAVs.zip) · [作者网盘](https://drive.google.com/drive/folders/1rmGWnb8g5eKrdi1IxDROI-1bCTETDNC3) |
| `MEMS test recordings/recording45.wav`、`recording50.wav`、`recording60%.wav` | 【无法核实】三份 WAV 的有无粮样及加工状态。文件头只提供音频格式与数据块，未找到解释数字或百分号的记录。 | 路径、全文件及固定提交文件树。 [MEMS 测试目录](https://github.com/cbalingbing/Rice-Acoustic-Sensor/tree/24ef5c79c0d2de2b8edd314025f56da99d1a9c41/MEMS%20test%20recordings) |
| README、代码与研究计划 | 【已核实事实】固定提交的递归文件树无 README、采集脚本、切片脚本或样品清单。唯一 `.Rhistory` 为零字节。根目录研究计划 PDF 是拟开展工作的描述，未建立粮样与发布文件的对应。 | 固定提交文件树、研究计划 PDF。 [文件树](https://api.github.com/repos/cbalingbing/Rice-Acoustic-Sensor/git/trees/24ef5c79c0d2de2b8edd314025f56da99d1a9c41?recursive=1) · [研究计划](https://github.com/cbalingbing/Rice-Acoustic-Sensor/blob/24ef5c79c0d2de2b8edd314025f56da99d1a9c41/Research%20Proposal_27Sept_Final.pdf) |

【已核实事实】CNN 论文明确标注稻谷的一组和 Food Security 论文里的米样一组，在作者描述的成虫数、含水率和裁切方案上有差异。Food Security §2.4 说明其论文分析去除首 4 min 和尾 3 min，保留 3 min，CNN §2.3.1 说明取 180–540 s 再进行滤波、归一化和切片。以下音频重合可核实到波形，不据此把任一篇论文的成虫数、日期、虫批或粮样标签逐条填入另一套文件。未找到能逐文件区分稻谷、糙米和精白米的证据。 [Food Security §2.3–2.4](https://doi.org/10.1007/s12571-024-01493-6) · [CNN §2.2.1、§2.3.1](https://cgspace.cgiar.org/bitstreams/5472a0d2-ad48-4ebb-b1a6-0c33d9f65663/download)

## 2 短片段与父录音映射

| 对象 | 结论 | 证据类型与出处 |
|---|---|---|
| GitHub 短包全量原始 PCM | 【已核实事实】1,500 个短 WAV 与全部 72 个 FOSE 长 WAV 比较，原样 PCM 在任意整数采样偏移下直接完全相等的短片段为 **0 个**。 | 两套固定提交 WAV，遍历偏移后对 80,000 个样本逐个复核。 [GitHub 短包](https://github.com/cbalingbing/Rice-Acoustic-Sensor/blob/24ef5c79c0d2de2b8edd314025f56da99d1a9c41/Insect_WAVs.zip) · [FOSE 长 WAV](https://github.com/cbalingbing/Rice-Acoustic-Sensor/tree/24ef5c79c0d2de2b8edd314025f56da99d1a9c41/Insect_wav_files_FOSE) |
| 谷蠹（*Rhyzopertha dominica*）短片段 | 【已核实事实】500 个中 **101** 个经逆增益后命中，涉及 **22** 个长 WAV。 【无法核实】其余 **399** 个。 | 逐样本全段相等、唯一候选父路径及偏移。 [映射明细](IRRI父录音映射.csv) |
| 米象（*Sitophilus oryzae*）短片段 | 【已核实事实】500 个中 **99** 个经逆增益后命中，涉及 **22** 个长 WAV。 【无法核实】其余 **401** 个。 | 逐样本全段相等、唯一候选父路径及偏移。 [映射明细](IRRI父录音映射.csv) |
| 赤拟谷盗（*Tribolium castaneum*）短片段 | 【已核实事实】500 个中 **88** 个经逆增益后命中，涉及 **22** 个长 WAV。 【无法核实】其余 **412** 个。 | 逐样本全段相等、唯一候选父路径及偏移。 [映射明细](IRRI父录音映射.csv) |
| GitHub 两套发布的重合与重复 | 【已核实事实】共 288 个短片段分别唯一对齐到 66 个长 WAV。每种的 `6hbp` 和 `12hbp` 两个约 3 min WAV 均无命中。命中起点为 180、190、200、210、220 s，各 66、66、66、66、24 个。短包另发现 **40 对** PCM SHA-256 相同的文件，都来自赤拟谷盗（*Tribolium castaneum*）且均未命中 FOSE。 | 完整 PCM 相等、重复哈希计数与采样偏移。 [映射明细](IRRI父录音映射.csv) |
| Google Drive 三个物种目录 | 【已核实事实】可见条目为 4,330、4,320、4,338 个。合计 12,988 个条目。每目录恰有 4,320 个不同编号文件名，编号 1–4,320 无缺号，合计 12,960 个不同文件名。额外的 28 个条目对应 28 对同名 WAV（谷蠹 10 对、赤拟谷盗 18 对），逐对读出的 PCM 相同。 【无法核实】未抽读的 Drive WAV 的逐条父映射。 | 三个公开嵌入目录的全部文件标签与 ID，额外同名项实际下载。 [谷蠹清单](https://drive.google.com/embeddedfolderview?id=1jIBKSIxJ9hQiYbRdqEvUk688DMUE8Vpb) · [米象清单](https://drive.google.com/embeddedfolderview?id=17PP6rRx5iaEXAvhAWIswQ0DNFIKMiyCj) · [赤拟谷盗清单](https://drive.google.com/embeddedfolderview?id=1IOtwX6sTWbCvHj8-VMaXbWixIlQPDV8X) |
| Drive WAV 抽样对齐 | 【已核实事实】实际读取 93 个不同 Drive 文件 ID，覆盖每种 13 个固定抽样编号以及全部同名两项。以同样两种表示扫描 72 个 FOSE 文件，原样命中 0 项，逆增益命中 **12 项**，涉及 **10 个文件名**（谷蠹 4、米象 4、赤拟谷盗 2）。含两个未收录于 ZIP 的 `(501).wav`，两者的父 WAV 起点均为 220 s。余 81 个抽样条目在本次条件下无命中。 | 实际下载、原始 PCM 扫描及逐样本复核。 [谷蠹 501 → RD22hbp](https://drive.google.com/file/d/18FAV_u8s4qgIFtgRkWYsL7s5bIW6Vsf-/view) · [米象 501 → SO20hbp](https://drive.google.com/file/d/1Ep7qmOVmZuKH0wFhWgXUFenofzIXSnOa/view) |

**复现方法**

1. 从固定提交取得 `Insect_WAVs.zip` 和 `Insect_wav_files_FOSE`。本次下载的 GitHub 文件逐一通过 Git blob SHA-1 与文件树校验。短包 SHA-256 为 `c69fea8f356772baf477a37df3480b27c748c58fe80018cd0f0c80c344e9429d`。目录号和片段顺序未用于限定候选父档。 [固定提交下载](https://github.com/cbalingbing/Rice-Acoustic-Sensor/archive/24ef5c79c0d2de2b8edd314025f56da99d1a9c41.zip)
2. 解出每个 WAV 的小端有符号 16 位单声道 PCM。直接比较保留原样样本。对明显的量化台阶，另求使 `短段整数 = floor(正增益 × 候选父整数)` 成立的增益区间。逐一复核短段全部不同幅值均能从候选整数及同一增益重建。本次 1,500 个短 WAV 各获得一套通过该检验的候选整数序列。这个公式是用于证据核对的经验变换，作者未发布具体归一化实现。
3. 选取变化明显的 8 样本短锚点，在全部长 WAV 上逐采样扫描。锚点命中后比较完整 80,000 个样本。匹配明细记录候选文件路径、零基起始采样值和增益区间。路径和偏移唯一表示在 **已核查的 72 个文件**中只有一处完整命中，具体日期、虫批及独立场次仍未核实。 [复现脚本](IRRI父录音比对.py) · [1,500 条比对明细](IRRI父录音映射.csv)

```powershell
python .\IRRI父录音比对.py "<固定提交解压所得仓库目录>" --out .\IRRI父录音映射.csv
```

Drive 抽样取每种编号 1、2、55、155、250、499、500、501、1440、1441、2880、2881、4320，并加入三个公开清单中全部同名的文件 ID。交集按不同文件 ID 去重。93 项均实读到单声道 8 kHz、16 bit、80,000 帧的 WAV。25 个可与 ZIP 同名核对的 Drive 条目都通过完整文件比较。

【已核实事实】例如 `R_dominica (9).wav` 对齐 `10hbp/RD10hbp.wav`，`S_oryzae (12).wav` 对齐 `11hbp/SO11hbp.wav`，`T_castaneum (55).wav` 对齐 `1hbp/TC1hbp.wav`，三个起点均为 180 s。无命中只说明在本次候选文件与已测试表示下未找到逐样本对应。短包的时间编号没有作者的时间戳和父档表，CNN 的论文切片描述也未给逐段映射。 [映射明细](IRRI父录音映射.csv) · [CNN 方法 §2.3](https://cgspace.cgiar.org/bitstreams/5472a0d2-ad48-4ebb-b1a6-0c33d9f65663/download)

## 3 匹配无虫对照

| 检查对象 | 结论 | 证据类型与出处 |
|---|---|---|
| GitHub FOSE 和短 WAV 包 | 【已核实事实】可用清单均为三种有虫处理的标签，未找到同装配确认无虫的文件条目或作者标注。 | 发行目录、ZIP 成员表、Food Security §2.3 的试验处理。 [FOSE](https://github.com/cbalingbing/Rice-Acoustic-Sensor/tree/24ef5c79c0d2de2b8edd314025f56da99d1a9c41/Insect_wav_files_FOSE) · [短 WAV 包](https://github.com/cbalingbing/Rice-Acoustic-Sensor/blob/24ef5c79c0d2de2b8edd314025f56da99d1a9c41/Insect_WAVs.zip) · [Food Security](https://doi.org/10.1007/s12571-024-01493-6) |
| Google Drive 的根与三目录 | 【已核实事实】可见根目录只有三个物种目录，完整子目录清单都是三个物种名称加编号，无单列的对照目录、无虫 WAV 或标注表。 【无法核实】作者未公开的原始录音中有无另外采集空白。 | 根目录、公开嵌入清单与 CNN §2.2–2.3。 [作者网盘](https://drive.google.com/drive/folders/1rmGWnb8g5eKrdi1IxDROI-1bCTETDNC3) · [CNN 出版版 PDF](https://cgspace.cgiar.org/bitstreams/5472a0d2-ad48-4ebb-b1a6-0c33d9f65663/download) |
| 三条根目录 MEMS 测试 WAV | 【已核实事实】三条均为 48 kHz、32 bit PCM、双声道，每条文件头记录 1,440,000 帧，只含 `fmt ` 和 `data` 块。 【无法核实】作者没有提供其装配、粮样或无虫真值，三条均不能作为确认负类。 | 文件头及仓库记录。 [MEMS 测试目录](https://github.com/cbalingbing/Rice-Acoustic-Sensor/tree/24ef5c79c0d2de2b8edd314025f56da99d1a9c41/MEMS%20test%20recordings) |
| 两论文的 baseline 与预处理 | 【已核实事实】Food Security §2.3 的 baseline 是三种有虫处理的重复录音。CNN §2.2.1 的粮样无虫表述涉及投放目标成虫前的样品准备。该节的正式录音流程包含目标成虫。两文数据声明均未登记独立的无虫 WAV 或配对字段。 | 作者方法、数据声明。 [Food Security §2.3](https://doi.org/10.1007/s12571-024-01493-6) · [CNN §2.2.1](https://cgspace.cgiar.org/bitstreams/5472a0d2-ad48-4ebb-b1a6-0c33d9f65663/download) |

## 4 许可证

| 对象 | 结论 | 证据类型与出处 |
|---|---|---|
| GitHub 固定提交及 Drive | 【已核实事实】GitHub 仓库 API 的 `license` 为 `null`，固定提交中未发现 `LICENSE`、`COPYING`、README 授权声明或逐 WAV 许可。网盘公开目录未见许可说明或数据使用条款。 | 仓库 API、固定提交文件树及网盘清单。 [仓库 API](https://api.github.com/repos/cbalingbing/Rice-Acoustic-Sensor) · [固定提交文件树](https://api.github.com/repos/cbalingbing/Rice-Acoustic-Sensor/git/trees/24ef5c79c0d2de2b8edd314025f56da99d1a9c41?recursive=1) · [作者网盘](https://drive.google.com/drive/folders/1rmGWnb8g5eKrdi1IxDROI-1bCTETDNC3) |
| Food Security 与 CNN 论文 | 【已核实事实】两篇文章的发布版本均声明 CC BY 4.0。Food Security 的许可段指向文章和纳入文章的材料，CNN 出版版第一页标明文章许可。两篇的数据可用性声明提供链接，未明确赋予所链 WAV 相同许可证。 | 出版者版权声明与作者数据可用性声明。 [Food Security 权利说明](https://link.springer.com/article/10.1007/s12571-024-01493-6#rightslink) · [CNN 出版版 PDF 首页](https://cgspace.cgiar.org/bitstreams/5472a0d2-ad48-4ebb-b1a6-0c33d9f65663/download) · [CC BY 4.0 条款](https://creativecommons.org/licenses/by/4.0/) |
| WAV 对外再分发 | 【无法核实】现有证据未提供可以依据的 WAV 通用再分发授权。GitHub 公开可见和在其服务内的 fork 权限范围见平台条款。拟发布原音频、处理后的音频或重打包时，先取得覆盖相应用途的录音许可或权利人书面授权。 | 权利声明适用对象与公开平台条款。 [GitHub 服务条款 D.5](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service#5-license-grant-to-other-users) |

## 5 未核实项与使用决定

| 缺口 | 使用决定与所需证据 |
|---|---|
| FOSE、ZIP、Drive 逐文件加工状态 | 【无法核实】需作者给出按原始文件和批次关联的粮样表。公开库登记保留“CNN 研究级稻谷”和“FOSE 逐文件未标”两个口径。 |
| ZIP 1,212 个未映射短段、完整 Drive 父映射，以及 66 个命中长 WAV 的真实独立性 | 【无法核实】需原始录音与切片清单，至少包含父路径/稳定 ID、采集时间、起止采样点、虫批及装配。已经验证的重合片段与对应长 WAV 在任何后续分组中一并归档。40 对逐样本相同的 ZIP 文件按各自重复组登记。 |
| 匹配确认无虫 | 【无法核实】需作者提供同粮样、同装配、同采样链、已确认无虫的录音与标签。静音、低幅值片段和 MEMS 测试文件均不作为真无虫负类。 |
| WAV 的许可范围 | 【无法核实】需文件或数据包许可，或可归档的权利人授权。公开附件可放来源链接、文件哈希、时标和核查方法。 |

【推断】**正式实验的纳入决定**　本轮证据不足以将 IRRI 文件纳入开题报告的正式已知虫种集合，确认无虫负类为 0。使用条件允许时，FOSE 和已经对齐的短段可做离线窄带分析或台架回放，按已验证的父路径和波形重复关系封组。未映射的 ZIP、未抽读的 Drive 项适合目录分析，单段回放须先确认可用性与用途。三条 MEMS 测试 WAV 只适合作为无标签的工程参考。文档的证据不支持将 IRRI 作为白米同域正式评价集。
