# RM27_HL_Vision

- 只做离线传统视觉与只读相机帧接入。无网络模型、跨帧代检、执行机构或串口输出。
- 原 Python 基线保持只读。开发使用 red-3 和 configs/official_sources.json 的 dev。按完整来源划分。测试集由独立验收人员在版本冻结后使用，不能根据测试分数继续调参。
- 性能以检测调用为单位。计时排除读盘、缩放、Bayer 模拟、绘制和编码。报告预热、调用数、重复次数、线程数和分位数。区分逐板匹配、帧命中、合成数据和真实相机。
- 每轮提交算法后再测量，在 experiments 中登记提交、结构、指标、失败和下一步。提交前运行 CTest。不要将第三方原片、外部标注或叠加视频提交到 Git。
- 历史分组按 configs/official_sources.json 溯源。依 experiments/bayer.md 和 extension.md，原 dev 中 25、44、65、70 为独立 Bayer 补测，45、54、62、68、69 为 BGR 补测。后续研发排除这些来源及所有 test。冻结标签 rm27-frozen-e11、rm27-frozen-bayer、rm27-frozen-release 不可移动。
- 用 tools/devset.py 的 data/seq 顺序解码结果复核标注。实验运行请使用独立输出目录，不要覆盖已封存的测试预测。
