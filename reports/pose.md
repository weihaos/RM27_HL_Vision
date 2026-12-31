# 从装甲板四角到相机坐标系中的位姿

**先确定需要的量。** 已知相机标定时，`ray.yaw_deg` 和 `ray.pitch_deg` 给出装甲板中心在相机视野中的方向。再给出发光框实际宽、高，`best.position_m` 才有米制尺度，`best.R_camera_from_plate` 才有板面三维姿态。没有相机到其他坐标系的实测外参时，所有输出都停留在相机坐标系。

## 同济参考参数

按[同济大学 SuperPower 公开项目说明](https://bbs.robomaster.com/article/803395)定位到 sp_vision_25。这里仅采用 [demo.yaml 第 65 至 67 行](https://github.com/TongjiSuperPower/sp_vision_25/blob/bd9f5e798fa3c6dd3b483ae6627796afb41c608d/configs/demo.yaml#L65-L67) 的相机矩阵与畸变系数，保留[原 MIT 许可](../configs/TONGJI_LICENSE.txt)。同仓库不同机器的内参有差异。配置没有明确声明标定分辨率，本次核对[配套 AVI](https://github.com/TongjiSuperPower/sp_vision_25/blob/bd9f5e798fa3c6dd3b483ae6627796afb41c608d/assets/demo/demo.avi) 的文件头，以演示画面 1440×1080 作为参考。该假设没有在本机真实相机上验证。

|文件|画面条件|输出用途|
|---|---|---|
|[pose_tongji_demo.yml](../configs/pose_tongji_demo.yml)|1440×1080，fx 1818.367、fy 1822.494、cx 751.062、cy 530.437|仅视线角示例|
|[pose_tongji_crop720.yml](../configs/pose_tongji_crop720.yml)|假定从上面画面 (80,180) 裁出 1280×720，焦距不变，主点各减 80、180|仅中心裁剪的示例|
|[pose_rm27_photo_720.yml](../configs/pose_rm27_photo_720.yml)|同济假设裁剪内参及[附录照片估算的 111 × 98 mm](armor_dimensions.md)|仅供 2027 点阵板位姿试算|
|[pose_synthetic.yml](../configs/pose_synthetic.yml)|独立合成相机，170×150 mm 人造矩形|全链路功能回归|

以上配置的 JSONL 都带有 `reference_only: true`。不要用它们声称得到了自己相机的准确方位或距离。全图缩放、先裁后缩、补边、传感器 ROI、镜头更换都会影响标定的适用性。对已知像素映射，若先裁掉左、上各 x0 和 y0，再用 OpenCV 像素中心约定缩放 sx、sy，焦距分别乘 sx、sy，主点更新为 `(cx-x0+0.5)*sx-0.5` 与 `(cy-y0+0.5)*sy-0.5`。同一镜头的纯裁剪和缩放保留畸变系数。检测器的 ROI 已返回全帧像素，传入完整画面尺寸即可。

[同济 2025 的装甲板模型](https://github.com/TongjiSuperPower/sp_vision_25/blob/bd9f5e798fa3c6dd3b483ae6627796afb41c608d/tasks/auto_aim/solver.cpp#L11-L25)用 135 或 230 mm 的横向距离和 56 mm 灯条长度。2027 年点阵板的四角取自发光边中心线的虚拟交点。[2027 制作规范 V1.1.0 图 3-16，印刷第 64 页](https://hz-rm-bbs-web-prod.oss-cn-hangzhou.aliyuncs.com/upload/39696/cbceb2b4a6c645dc9c627b0acc0c2e99/RoboMaster%202027%20%E6%9C%BA%E7%94%B2%E5%A4%A7%E5%B8%88%E9%AB%98%E6%A0%A1%E7%B3%BB%E5%88%97%E8%B5%9B%E6%9C%BA%E5%99%A8%E4%BA%BA%E5%88%B6%E4%BD%9C%E8%A7%84%E8%8C%83%E6%89%8B%E5%86%8CV1.1.0%EF%BC%8820261230%EF%BC%89.pdf#page=65) 标注的 111×96 mm 是有效检测区域尺寸，图中未标出四条发光边的中心线间距。[官方资料和附录估算](armor_dimensions.md)给出了试算依据和限制。验收时需分别核实左右发光边中心距和上下发光边中心距，单位换为米。同一比例下，尺寸误差会按比例传给单目测距。

## 接入

重新编译时保留默认开关 `RM27_POSE=ON`。检测器本体仍链接 OpenCV core 和 imgproc。位姿模块另需 calib3d。安装后的消费者使用 `find_package(RM27 1.1 CONFIG REQUIRED)` 与 `target_link_libraries(my_app PRIVATE RM27::pose)`。可在纯检测构建时传入 `-DRM27_POSE=OFF`。

```cpp
#include <rm27/pose.hpp>
#include <iostream>

void inspect(const cv::Mat& bgr, rm27::Detector& detector,
             const rm27::PoseSolver& solver) {
    for (const auto& d : detector.detect(bgr)) {
        auto p = solver.solve(d, bgr.size());
        if (p.status == rm27::PoseStatus::BearingOnly) {
            std::cout << "ray " << p.ray->yaw_deg << ' ' << p.ray->pitch_deg << '\n';
        }
        if (!p.best) continue;
        const auto& s = *p.best;
        std::cout << "XYZ(m) " << s.position_m << " range(m) " << s.range_m
                  << " yaw(deg) " << s.bearing.yaw_deg
                  << " pitch(deg) " << s.bearing.pitch_deg << '\n';
        if (!p.orientation_ambiguous)
            std::cout << "R_camera_from_plate " << s.R_camera_from_plate << '\n';
    }
}
```

在视频循环外构造 `rm27::PoseSolver solver(rm27::loadPoseConfig("camera.yml"));`。基于本机标定创建单独的 OpenCV YAML 文件，填入 image_width、image_height、camera_matrix 和 distort_coeffs。支持扁平序列或 OpenCV 矩阵，畸变也支持 distortion_coefficients 键。只适用于针孔相机，已校正图像使用校正后的内参和空畸变数组。显式鱼眼模型会被拒绝。未知型号不要套用针孔四参数。含尺寸的写法见合成示例。可通过 `plate_sizes_m` 下的 `all` 配置通用宽高，也可只写 `id1`、`id3`、`id4`、`id7`、`base`、`outpost` 中实测过的类别，每项形如 `[宽度米, 高度米]`。分辨率不匹配会抛出异常。

## 每帧只用一组角度

调用 [PrimarySelector](../include/rm27/primary.hpp) 从同帧各块板中选一块，或在 `rm27_video` 使用 `--pose 相机.yml --primary-only`。此时 JSONL 只含帧号、分段耗时和 `primary`。有观测时同时读取其 `pitch_deg` 与 `yaw_deg`，无有效观测时 `primary` 为 null。去掉 `--primary-only` 可同时查看全部板的解算记录。见[调用示例与单板输出回放](../experiments/primary.md)。

## 整车中心模式

若希望旋转时输出四块板所在圆环中心的方向，使用 [BodyTracker](../experiments/body.md)。C++ 命令行的 `--body-only` 只导出 `body`。诊断模式 `--body` 保留 `primary` 和逐板记录。`primary` 表示单块板中心，`body` 表示装甲板所在高度的旋转中心。

## 输出约定

相机原点为光心，+X 向右，+Y 向下，+Z 向前。距离为三维欧氏范数，光轴深度为 Z。yaw 向右为正，pitch 向上为正，单位为度。板坐标以灯框中心为原点，正视时 +X 向右，+Y 向下，+Z 进入板面。

|JSONL 字段|含义|
|---|---|
|detections[i].pose.ray|去畸变后对角线交点的视线角。若标注不可用或为推断边，可为空。|
|pose.best.position_m、range_m|从相机光心到板中心的向量和距离，单位米。|
|pose.best.bearing|用三维中心计算 yaw 和 pitch。与像素射线可能有小差异。|
|pose.best.R_camera_from_plate|3×3 旋转矩阵。板坐标乘该矩阵再加 position_m 得到相机坐标。|
|pose.best.normal|板坐标 +Z 方向在相机中的 yaw 和 pitch，不含绕法线的滚转。|
|pose.best.rms_px|四角重投影的二维欧氏均方根误差，单位像素。|
|pose.alternate、orientation_ambiguous|第二个物理解及双解接近提示。备选仅供诊断，可能超出误差门限。|
|ms、pose_ms|每帧纯检测耗时和该帧所有候选解算耗时之和，分别计时。|

四角须按左上、右上、右下、左下排列。默认拒绝非凸、退化、短边或有效厚度小于 4 px 的四边形，以及通过三边补出的检测。使用 [OpenCV 的通用平面 IPPE](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)，只保留角点均在相机前且朝向一致的候选。按畸变像素域重投影误差排序。最小误差超过 1.5 px 时不给出米制结果。第二解与第一解的误差差值不超过 `max(0.5 px, 2 × 最小 RMS)` 时标记朝向歧义。数值为本次工程启发式默认值，无法保证未标记的朝向必然正确。单帧没有历史补帧。无检测时 detections 数组为空。对直接使用射线的应用，先检查状态为 ok 或 bearing_only。

## 复现与已知局限

```bash
cmake -S . -B build-pose -DCMAKE_BUILD_TYPE=Release -DRM27_NATIVE=ON -DRM27_LTO=ON
cmake --build build-pose -j4
ctest --test-dir build-pose --output-on-failure
mkdir -p results/demo
build-pose/rm27_pose_bench > results/demo/pose_bench.json
python3 tools/pose_replay.py --exe build-pose/rm27_video --report results/demo/replay.json
build-pose/rm27_video data/pose_replay/panels.avi results/demo/pose.jsonl --pose configs/pose_synthetic.yml
```

在本机另有红 3 视频时，可运行 `build-pose/rm27_video data/red-3.mp4 results/demo/angles.jsonl --pose configs/pose_tongji_crop720.yml` 查看参考输出。该片缺少匹配内参。898 帧的 1350 个原检测均未改变，1329 个得到示例视线角，另 21 个因推断边跳过。无米制真值，见[记录](../results/pose/illustrative_run.json)。

[位姿实验记录](../experiments/pose.md)区分理想角点扰动、合成视频和实拍接口回放。后续最重要的工作是获取本机参数和新板中心距，解决高倾角下的朝向歧义，独立检查画面边缘与远距离的系统偏差。
