# 单帧输出一组板中心方向

要求是从当前帧的测量中选一块板，返回其中心的 Pitch、Yaw。两块板的中心投影位于不同位置，直接取均值可能落在板间空隙。相机中心视线、板面法线和整车中心是不同的量。这里仅输出前者以及可用时的板中心 XYZ、距离。

## C++ 接口

链接 `RM27::pose`。每个相机流各建一个选择器，连续处理有序帧，包括无检测的帧。回放跳转、换相机、裁剪方式改变或时间中断后调用 `reset()`。历史仅用于匹配与切换判断，返回的观测来自当前帧。

```cpp
#include <rm27/primary.hpp>
#include <iostream>

void readFrame(rm27::Detector& detector, const rm27::PoseSolver& solver,
               rm27::PrimarySelector& selector, const cv::Mat& frame) {
    auto ds = detector.detect(frame);
    std::vector<rm27::PoseResult> poses;
    poses.reserve(ds.size());
    for (const auto& d : ds) poses.push_back(solver.solve(d, frame.size()));
    const auto main = selector.select(ds, poses);
    if (!main) {
        std::cout << "no_observation\n";
        return;
    }
    const auto& p = poses[main->detection_index];
    std::cout << main->bearing.pitch_deg << ' ' << main->bearing.yaw_deg;
    if (p.best) std::cout << ' ' << p.best->position_m << ' ' << p.best->range_m;
    std::cout << '\n';
}
```

命令行可直接导出单组角度。若需诊断全量候选，去掉 `--primary-only`，`primary.detection_index` 对应 `detections` 的零基下标。`select_ms` 单独统计选择耗时。

```bash
mkdir -p dist/check
build-release/rm27_video data/red-3.mp4 dist/check/one.jsonl --pose configs/pose_rm27_photo_720.yml --primary-only
```

## 选择与失效

1. 排除补边、解算失败和无效角度。米制有效解优先，使用 `best.bearing`。仅有相机标定时可输出 `bearing_only` 的中心视线角，XYZ 与距离为空。
2. 起始时选投影面积最大的有效板。后续帧在同颜色、同类别中按图像中心位移寻找上次选中的板，最大匹配距离为两次板高的平均值。匹配成功后优先延续该颜色和类别。
3. 同类另一板投影面积超过当前板的 1.25 倍时立即换板。仅略大时要求它连续两帧占优。上一块板失效时立即从本帧有效板中重新选择。没有有效板时清空历史，返回 `std::nullopt`。不平滑、不输出历史角度。
4. 这是相邻帧关联。不同车若颜色、类别相同，靠近或交叉时可能混淆。不能用这个索引表示持续的车辆身份。如有指定颜色，调用检测器时就过滤。

## 开发片回放

以下使用同一段 red-3 开发录像的 898 帧和同济示例内参。没有真实位姿标注。先测旧 A 槽，再试面积与分类分数乘积配固定切换门限，最后改为面积比较加短时确认。三次回放的 1,350 个检测结果一致。仅对比选择行为，不能据此估计分类、召回、角点或测距精度。

|实验及提交|选择方法|大幅变化次数|5 帧内反向变化对|最大换板延后|
|---|---|---:|---:|---:|
|S0 `b3b0e32`|直接读旧 A 槽|47|2|基准|
|S1 `01a4b1a`|面积乘分类分数，固定 25% 优势|45|0|4 帧|
|S2 `796246b`|大幅领先立即换，轻微领先连续两帧确认|45|0|1 帧|

相邻中心单位视线夹角超过 2° 计一次大幅变化。该界限仅用于事后统计，改用 1°、3°、4° 得到相同次数。相邻变化间距不超过 5 帧时归为一组，Yaw 变化方向相反计一对。三版均为 45 组，每组的净方向一致。以旧版各组最后一次变化为参照，S2 有 18 组同帧，27 组晚 1 帧。30 FPS 下晚一帧为 33.3 ms，属于切换时刻差异。S2 的 898 帧均有观测，其中 893 帧有板面朝向双解提示。转动使可见板变化，换板时角度仍会跳变。连续段相邻视线变化 P95 在 S0、S2 均约为 0.53°。

第 664–667 帧的旧 A 槽 Yaw 为 −0.84°、−5.93°、−0.35°、−5.22°。第 666 帧的左板重投影残差过大。S2 输出 −0.84°、−0.57°、−0.35°、−5.22°，在第 667 帧换板。用蓝色过滤回放同一红色视频，898 帧均为空值。该检查仅验证无候选时的接口行为。

## 对照同济框架

[同济 2025 Tracker](https://github.com/TongjiSuperPower/sp_vision_25/blob/bd9f5e798fa3c6dd3b483ae6627796afb41c608d/tasks/auto_aim/tracker.cpp#L180-L293)管理跟踪状态并用多块板更新一个目标。[Target](https://github.com/TongjiSuperPower/sp_vision_25/blob/bd9f5e798fa3c6dd3b483ae6627796afb41c608d/tasks/auto_aim/target.cpp#L138-L238)进行板位关联和整车状态估计。[2027 教程的仿真示例](https://github.com/TongjiSuperPower/sp_vision_tutorial_27/blob/90eb514368acb7f7fd12454c5aba60d427f67e7c/lecture5/sim/scene.py#L61-L81)借助仿真已知几何选择观测，实拍没有这些先验。

单板选择器的职责限于当前可见板。后续[整车级实验](body.md)另行实现短时遮挡重关联、车体中心及角速度估计。下一步优先使用实际相机的 K、D 和发光边中心距做距离与角度真值验证。若以车体为参考系，还需相机安装外参和图像与姿态时间对齐。应在多车交叉、遮挡及变速旋转的独立录像中评估身份切换和恢复时间。
