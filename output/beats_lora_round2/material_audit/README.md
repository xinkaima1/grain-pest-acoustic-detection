# 第二轮分粮样审计与独立背景复测

保留了对归档四组逐窗预测的复算、按整日留出的诊断性重训以及归档 D 权重的无虫复测。指标使用 10 秒窗口和 0.50 阈值。含虫窗口为日志弱标签。

- [分粮样与虫种核查](分粮样与虫种核查报告.txt)
- [确认无虫复测](d_negative_retest/D组无虫复测.txt)
- [原四组逐条件汇总](fixed_split_by_material_species.csv)
- [整日留出条件和结果](supplemental_holdout_by_material_species.csv)
- [无虫逐窗分数](d_negative_retest/predictions.csv)

原 D 模型在第二轮独立玉米片背景中误报 4/59，在附加面粉录音中误报 0/71，在附加湿米录音中误报 253/336。三个条件各来自一条父录音。D 模型已见过现有干白米无虫录音，原 D 模型的独立干白米误报率缺有效分母。另行重训的背景迁移诊断与归档 D 的结果分别列示。

在仓库根目录运行 python output/beats_lora_round2/summarize_material_audit.py，从归档模型输出复算按粮样和虫态聚合。完整复测需按仓库首页准备数据缓存与权重。保留复测脚本和清单，录音从公开源重建。
