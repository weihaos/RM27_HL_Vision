# 检测计时与离线回放

以下命令在工程根目录执行，目标名为 `rm27_bench`。使用 Release 构建，在同一台主机依次运行各版，避免同时编译、转码或运行另一套基准。确认输入是 1280×720 视频，程序保留原分辨率。

```bash
tag=$(git rev-parse --short HEAD)
build/rm27_bench data/red-3.mp4 --tag "$tag" --all --csv results/matrix.csv
build/rm27_bench data/red-3.mp4 --tag "$tag" --mode offline --format all --csv results/offline.csv
python3 benchmarks/analyze.py results/matrix.csv results/offline.csv > reports/timing.md
```

默认只测 BGR 全图双颜色单线程。用 `--all` 选择 BGR 和模拟 Bayer、全图和中心 ROI、双颜色和指定红色、单线程和双线程，共 16 组。后续选项可缩小范围，例如 `--all --area full --team both`。单独测蓝色使用 `--team blue`。不写 `--csv` 时 CSV 送到标准输出，进度送到标准错误。可加 `--raw results/samples.csv` 保存各轮每次调用的源帧号、板数和阶段耗时。文件会被覆盖，实验请使用独立文件名。

- 每组每轮先预热 300 次，再从第 0 帧开始实测 10000 次，连续三轮。用 `--warmup`、`--calls`、`--rounds` 调整，低于规范仅供诊断。默认帧池取开头连续 96 帧，按顺序循环读取，每次均运行检测。短视频取全部可解码帧。720p BGR 池约 253 MiB，模拟 Bayer 池约 84 MiB。用 `--pool N` 改变连续样本范围。帧池反复重放适合测量时延，不反映独立样本量或整段准确率。
- `detect` 模式在计时外解码，BayerRG8 取 BGR 像素生成 RGGB 马赛克，左上为 R，无法验证相机 RAW 的增益、噪声或曝光。中心 ROI 宽高各为全图一半。检测调用仍传入完整输入和 ROI 参数。程序按组设置 OpenCV 线程数和检测器的并行开关，双线程允许内部并行，实际并行度取决于调度。
- `total` 用 steady_clock 包围一次 detect，包含返回结果构造和内部计时开销，不含解码、绘制、写盘或返回值析构。六阶段由检测器内置计时提供。外部总耗时单独测量，各阶段分位数不可直接相加。
- `offline` 模式顺序读取视频。read 包含 VideoCapture 读取、解码和解码器输出 BGR。convert 是输入准备，BGR 只取引用，模拟 Bayer 加入马赛克构造。offline_total 从读帧前至 detect 返回，包括文件结束后自动重开所用时间。每轮开始前已打开视频，首次 read 的开销计入。解码器可以自行启用工作线程。无采集设备、驱动时间戳或跨线程队列，无法验证海康相机端到端时延。
- CSV 中 round 为 all 时合并所有轮次原始样本后统计，warmup 为总预热次数。P50、P95 和 P99 对排序序列按 `(N-1) × p` 线性插值。throughput_fps 用实测调用数除以整个采样循环耗时，包括调用之间的循环、结果析构和样本记录，不含预热、统计和写盘。同一轮每个阶段行重复给出整轮耗时、吞吐和输出板数，勿累加。boards 只供检查各模式输出工作量，不能直接计算正确率或召回率。
- `analyze.py` 输出按组汇总表，任一轮超出相应预算即标记超限。仅判定检测耗时，未做逐板匹配，离线行不参与延迟验收。
