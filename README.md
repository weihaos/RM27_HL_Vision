# RM27_HL_Vision

面向 RoboMaster 2027 点阵装甲板的独立 C++17 库。CPU 单帧检测，可读入 BGR8 和 BayerRG8，支持红蓝双检、单色和指定 ROI。单帧检测独立完成，跨帧关联由可选跟踪器处理。没有神经网络、串口或执行机构代码。此目录与原 Python 工程分离。

**1.2 多车跟踪**　新增[多车关联、非等半径整车模型](experiments/multi.md)、[棋盘自动标定](reports/calibration.md)和[独立评分](reports/multi_independent.md)。只要一组车心角度时使用 `--multi-only`。独立合成测试的逐车精确率为 99.89%，召回率为 97.98%，实拍多车与本机标定尚待验证。

**相机坐标系位姿**　1.1 版增加 [RM27::pose 接口](reports/pose.md) 及 [单独测试](experiments/pose.md)。传入匹配的针孔标定，可取得中心视线 yaw 和 pitch。再给出发光框的中心线间距，可得到三维位置、距离、旋转矩阵和双解警告。同济示例内参及[2027 发光框照片估算值](reports/armor_dimensions.md)仅供离线试算。

**检测器验收结论**　本机检测耗时达标。实拍逐板召回、泛化分类率和 0.5 px 角点目标尚未全部通过。发布版采用 E20 的 BGR 角点定位和 E17 的 Bayer 前端，算法冻结于 `rm27-frozen-release`，完整交付标签为 `v1.0.0`。

- [最终报告](reports/final.md) · [逐项耗时](reports/release-timing.md) · [独立验收](reports/independent.md) · [补测](reports/supplement.md)
- [每轮实验](experiments/README.md) · [结构迭代](experiments/iterations.md) · [完整复现](reports/reproduce.md) · [数据与标注](reports/data.md) · [纯库测试](reports/ops_final.md)

实拍视频及其衍生图像留在本地。下方示例可生成带标注的合成视频，单独验证编译、检测和评估流程。

## 编译与运行

需要 CMake 3.16+、C++17 和 OpenCV 4。检测器本体只链接 core、imgproc。默认增加的位姿库另需 calib3d，可用 `-DRM27_POSE=OFF` 关闭。视频与基准工具另需 videoio、imgcodecs。评估脚本使用 Python 3、NumPy、cv2，数据准备还需要 FFmpeg 和 ffprobe。检测器运行时无需 Python、配置文件或模型。位姿计算需要显式的标定参数。

```bash
git clone https://github.com/weihaos/RM27_HL_Vision.git
cd RM27_HL_Vision
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DRM27_NATIVE=ON -DRM27_LTO=ON
cmake --build build-release -j4
ctest --test-dir build-release --output-on-failure
```

下面的合成演示需要 Python 3、NumPy 和支持 FFV1 的 OpenCV。合成图像和检测器使用相同码表，结果仅用于功能测试。实拍数据的测量条件见[验收报告](reports/final.md)。

```bash
mkdir -p results/demo
python3 tools/synthetic_stress.py
build-release/rm27_video data/stress/stress.avi results/demo/frames.jsonl --overlay results/demo/overlay.mp4
python3 tools/synthetic_stress.py --pred results/demo/frames.jsonl --report results/demo/metrics.json
```

使用自己的 1280×720 视频测速时，请将以下路径替换为实际文件。

```bash
build-release/rm27_bench /path/to/video.mp4 --all --csv results/demo/matrix.csv
python3 benchmarks/analyze.py results/demo/matrix.csv
```

视频工具逐帧输出 JSONL，参数有 `--team red|blue|both`、`--threads 2` 和 `--bayer`。最后一个选项从解码后的 BGR 采样生成模拟 RGGB，仅覆盖软件路径。基准默认每轮先预热 300 次，再计时 10000 次，共三轮。完整运行见 [benchmarks](benchmarks/README.md)。

## 多车跟踪和自动标定

每帧只需要一组车心 Pitch、Yaw 时，在 C++ 使用 `MultiBodyTracker::update()` 返回的 `primary`，在视频程序使用 `--multi-only` 并读取 `body`。同一条轨迹可交替使用来自同车不同面的装甲板。未观测到车时输出空值。仅需某块板的角度时用 `--primary-only`。

```bash
# 打印时选择 A4 横向、实际大小 100%，实测格长和两条 100 mm 线
python3 tools/checkerboard.py dist/board.pdf

# 视频或照片目录均可，按打印实测值修改格长
python3 tools/calibrate.py checkerboard.mp4 configs/local/intrinsics.yml \
  --cols 9 --rows 6 --square-mm 25

# 确认本机镜头和发光边中心距后，写入另一份含板尺寸的配置
python3 tools/calibrate.py checkerboard.mp4 configs/local/camera.yml \
  --cols 9 --rows 6 --square-mm 25 --measured \
  --plate-mm "${RAIL_WIDTH_MM:?请设置实测宽度}" "${RAIL_HEIGHT_MM:?请设置实测高度}"

# 启用两组半径独立估计，初值可以相同，每帧最多输出一个车心
build-release/rm27_video input.mp4 out.jsonl --pose configs/local/camera.yml \
  --multi-only --radius-m 0.25 --second-radius-m 0.25

# 导出每帧单主车 CSV、所有实测轨迹 CSV、JSONL 与视频
python3 tools/pose_export.py input.mp4 dist/replay --multi \
  --pose configs/local/camera.yml --second-radius-m 0.25
```

仅有内参且未填写发光框间距时，可用 `--primary-only` 求单板中心视线角。求 XYZ、距离和整车中心需要正确的尺寸。仅在各类板共用同一实测尺寸时使用全局 `--plate-mm`。示例内参、估算尺寸和半径先验均不能替代本机实测。模型假设相机固定、四板同高、旋转轴平行相机 Y 轴。

- [相机标定与质量检查](reports/calibration.md) · [多车接口和迭代记录](experiments/multi.md) · [实拍二维标注](reports/real_tracks.md)
- [独立合成验收](reports/multi_independent.md) · [数据集和评分规则](reports/multitrack_eval.md) · [原始指标](results/multi/)

### 一键回归

```bash
python3 -B scripts/verify_multi.py
# 如果有配套的独立验收包，可以仅凭冻结记录复核分数
python3 -B scripts/rescore_multi.py dist/RM27-holdout.zip
```

第一条命令构建 C++ 工程、运行 CTest 和 Python 单元测试，生成两段合成开发视频，逐帧测试并二次评分。它会核对单车主输出、多车诊断及 CSV，默认把记录写入新的 `data/verify-*`，不运行独立测试。需要 Python 3.10、NumPy、OpenCV 含 FFV1 解码与编码，安装 poppler-utils 后还会检查 PDF 角点。开发回归阈值为逐车精确率至少 99%、召回率至少 95%、匹配车心平均误差小于 40 mm，并检查空场、隐藏车、可见期 ID 及主输出一致性。这些阈值用于发现开发回退，原始实拍逐板验收目标保持不变。

第二条命令读取单独提供的合成验收包，在临时目录核对文件与冻结摘要，重新计算分数并逐字节比较报告。全程不执行检测器，不改写原始预测。换平台后若数值库存在浮点差异，逐字节检查也可能失败。

## 单车中心跟踪

`--body` 适合固定相机下单台四板机器人的离线回放。它把同帧一块或两块装甲板关联到车体模型，每帧只导出一组**车身旋转中心**的 XYZ、距离、Pitch、Yaw 和角速度。无可靠观测时返回空值。若需要一块可见板的中心，继续使用下节的默认模式。两种角度代表不同的空间点。

```bash
python3 tools/pose_export.py data/red-3.mp4 dist/body-demo --body \
  --pose configs/pose_rm27_photo_720.yml --credit GKD-RM-Lab \
  --note '同济参考内参   /   四板等距模型   /   灯框尺寸估算'
```

输出为 `RM27-body.mp4`、`RM27-body.csv` 和 `body.jsonl`。默认半径先验 0.25 m 可用 `--radius-m` 修改。只导出数据可加 `--csv-only`。也可直接使用 `build-release/rm27_video input.mp4 out.jsonl --pose configs/local/camera.yml --body-only`。

[整车接口、假设和实测结果](experiments/body.md) · [C++ 头文件](include/rm27/body.hpp) · [独立合成验收](results/body/holdout_pooled.json)

## 导出 XYZ、距离、Pitch 和 Yaw 演示视频

使用上面的 Release 构建，准备一段本地恒定帧率视频。检测与位姿解算在 C++ 中逐帧执行。Python 导出 CSV 并绘制回放，需安装 NumPy、OpenCV、Pillow 9 以上、Noto Sans CJK 和 DejaVu 字体，以及带 libx264 的 FFmpeg。以下示例使用 [GKD-RM-Lab 的 red-3.mp4](https://github.com/GKD-RM-Lab/rm-armor27/blob/main/examples/red-3.mp4)，仅供检查输出格式与视频效果。实拍素材和衍生视频不随仓库分发。

```bash
python3 tools/pose_export.py data/red-3.mp4 dist/primary-demo \
  --pose configs/pose_rm27_photo_720.yml \
  --note '同济参考内参   /   发光框估算 111 × 98 mm' --credit GKD-RM-Lab
```

默认每帧只选一块板，导出 `RM27-primary.mp4`、每帧一行的 `RM27-primary.csv` 和 `primary.jsonl`。取 `primary.pitch_deg` 和 `primary.yaw_deg`，两者始终来自同一块板。无有效观测时 JSON 为 `"primary": null`，CSV 标记 `valid=0`，角度和距离留空。[C++ 接口与换板实验](experiments/primary.md)说明了同号多板、断帧和旋转时的处理。

- 使用 `--team red` 或 `--team blue` 指定颜色。默认双检。若只需数据，添加 `--csv-only`，无需安装 Pillow、字体或 FFmpeg 命令行。自定义构建目录可加 `--exe build-pose/rm27_video`。
- 多板诊断加 `--all-boards`，保留原来的 `RM27-pose.mp4`、逐板的 `RM27-pose.csv` 和 `predictions.jsonl`。A、B 是当帧显示顺序，优先选择有完整解的板，再按面积降序，和主板选择相互独立。`frame` 和原始检测索引 `detection_index` 从 0 开始。
- X 向右、Y 向下、Z 向前，单位为米。距离为 XYZ 的欧氏范数。Pitch 向上为正，Yaw 向右为正，单位为度。完整解取 `best.bearing`，即相机到板中心的方向。标出“朝向双解”时，板面法线方向仍有歧义。
- 未配置尺寸时只显示 `ray` 视线角。解算被拒时数值为空，不沿用上一帧。`reference_only=1` 表示本次为试算。同济样例与原片相机没有匹配标定，111 × 98 mm 来自附录灯效图的估算。实际误差需实机测量。

**切换本机相机**　把实测 OpenCV YAML 放在 `configs/local/camera.yml`，该目录由 Git 忽略。按[标定接口](reports/pose.md)核对 `image_width`、`image_height`、`camera_matrix` 和 `distort_coeffs`。如仍用估算灯框，在自己的 YAML 中保留 `plate_sizes_m` 和 `reference_only: 1`。如果只需要视线角，可以省略 `plate_sizes_m`。

```bash
python3 tools/pose_export.py data/my-camera.mp4 dist/my-camera --pose configs/local/camera.yml
```

## 独立部署

```bash
cmake -S . -B build-lib -DCMAKE_BUILD_TYPE=Release -DRM27_TOOLS=OFF -DBUILD_TESTING=OFF
cmake --build build-lib -j4
cmake --install build-lib --prefix "$PWD/dist-portable"
```

上面采用默认可移植编译选项。需要动态库时加 `-DBUILD_SHARED_LIBS=ON`。本机性能版使用 -O3、-march=native、LTO，目标 CPU 不同应重新编译。给调用方 CMake 传入 `-DCMAKE_PREFIX_PATH=/已有安装目录`，然后链接导出目标。

```cmake
find_package(RM27 1 CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE RM27::rm27)
```

```cpp
#include <rm27/detector.hpp>
#include <iostream>

void inspect(rm27::Detector& detector, const cv::Mat& bgr) {
    rm27::Timing stages{};
    auto plates = detector.detect(bgr, rm27::Format::BGR8, rm27::Team::Both, {}, &stages);
    for (const auto& p : plates) {
        std::cout << rm27::name(p.team) << ' ' << rm27::name(p.label)
                  << ' ' << p.score << ' ' << p.quad[0] << '\n';
    }
}
```

- 每个调用线程长期持有自己的 `rm27::Detector detector;`，实例会复用暂存区。启用内部并行时先设置 `cv::setNumThreads(2)`，构造参数用 `rm27::Config cfg;` 和 `cfg.parallel = true;`。OpenCV 线程数是进程级设置。
- 传入整帧和非空 `cv::Rect` 做 ROI 检测，空矩形默认全图。Bayer 输入必须为 CV_8UC1，原点为红像素，像素顺序 RGGB，奇数起点向内对齐。BGR8 为 CV_8UC3。支持非连续步长。越界 ROI、非法格式会抛出异常。
- `quad` 按左上、右上、右下、左下给出原输入坐标中的发光边中心线交点。类别为 1、3、4、7、base、outpost。相关得分、前两名分差、边响应及推断标志用于诊断，不能直接解释为概率。计时字段单位为 ms。
- [海康接口](include/rm27/hik.hpp) 可接 MVS 的 MV_FRAME_OUT。SDK 获取帧后立即调用 `auto f = rm27::hik::fromMvs(frame, pitch);`，再调用 `auto s = rm27::hik::process(detector, f);`。填充行要给出真实字节跨度。Frame 只借用缓冲区，在 process 完成后才能由 SDK 归还。异步转交时须延长缓冲区有效期或先复制。接口记录主机收到帧之后的等待、准备和检测时间。没有设备曝光时间同步，海康实机端到端未验证。

## 数据与研发

```bash
python3 tools/official.py --ids 21 11
python3 tools/annotate.py data/official/21_5m_B7.mp4 results/demo/manual.json --step 30
python3 tools/search.py --exe build-release/rm27_video --corners-dev --out results/demo/search.csv
```

搜索前按复现指南准备开发视频、红 3 标注和合成序列。工具只读开发源。标注工具支持缩放、四角、类别、阵营、忽略区、空帧和撤销。地址跳转使用顺序解码。历史分组及补测边界以 [AGENTS.md](AGENTS.md) 为准。Git 保留可复核的汇总、脚本及自建框标注。原片、外部手标、逐帧预测、单次耗时、图集和 MP4 留在本机，遵循各素材的使用限制。

本工程基于用户提供的点阵表和独立实现。参考 [Heuristic Learning](https://trinkle23897.github.io/beating-neural-nets/)、[GKD 的前端思路及使用声明](https://github.com/GKD-RM-Lab/rm-armor27/blob/main/NOTICE.md)、[Navigator 角点定义](https://github.com/Navigator-Vision-Algorithm-Team/Armor-Detector-2027) 和 [组委会研发素材](https://bbs.robomaster.com/wiki/20204847/2320889?source=7)。没有将第三方项目源码或受限视频并入发布源码。外部资料的使用权不随本工程转让。
