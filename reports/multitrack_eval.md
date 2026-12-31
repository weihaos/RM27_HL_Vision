# 离线多车合成验收

复核本次冻结报告建议运行 `python3 -B scripts/rescore_multi.py dist/RM27-holdout.zip`。开发和回归用 `python3 -B scripts/verify_multi.py`。以下是手工运行流程，每次推理需使用新目录，`--run` 会在指定目录写预测。重新评分时只用 `--score-only`。同一组独立真值公布后不再作为新版本的盲测集。

仅使用独立合成视频，输出单位为米、度和弧度每秒。Python 3.10、NumPy、OpenCV 和 FFV1 编解码器已在本机验证。将 `tools/multitrack_eval.py` 与工程已有的 `tools/body_synth.py`、`tools/synthetic_stress.py`、`configs/patterns.json` 和 `configs/pose_synthetic.yml` 一起使用。

```bash
python3 -B tools/multitrack_eval.py --dir data/multi-dev --split dev --prepare
python3 -B tools/multitrack_eval.py --dir data/multi-dev --run build-release/rm27_video
python3 -B tools/multitrack_eval.py --dir data/multi-dev --score-only
python3 -B tools/multitrack_eval.py --dir data/multi-test --split holdout --prepare
```

代码冻结后，仅用确定的版本运行独立验收。

```bash
python3 -B tools/multitrack_eval.py --dir data/multi-test --run build-release/rm27_video
python3 -B tools/multitrack_eval.py --dir data/multi-test --score-only
```

两个集合分别有两条完整视频。开发集为 50 fps，每条 350 帧。独立验收集为 72 fps，每条 576 帧。每条视频首尾各半秒空场，中间两车同时在场。crossing 同队同号迎面横穿，远车受近车不透明外壳遮挡。mixed 队色与编号均不同，使用错开的纵向高度。每车四块板，两组对边以不同半径交替排列。近车额外消失 3 帧，远车额外消失约三分之二秒。不同集合采用不同整段轨迹、旋转、标记、半径和随机种子。检测器只得到视频、标定和两组相同的 0.25 m 初值。

- manifest.json 记录源文件、标定、点阵、视频和真值的 SHA-256。run.json 记录二进制与逐帧预测的摘要。逐帧预测含运行时间，独立推理时该摘要会变化。
- multitrack_metrics.json 提供分场景和合计结果。统计单位是每帧每辆车。任一正向板投影面积仍有像素可见，即计为可见样本，极窄可见区域也计入分母。遮挡按像素投影面积计算，部分遮挡另列。
- 匹配先要求队色、类别一致和三维中心距离不超过 0.35 m，再使匹配数量最多、中心距离和最小。多余输出记为误检，无匹配可见车记为漏检。未匹配输出若对应全遮挡车辆，会同时计入 hidden_outputs。空场另列帧数与误检数。
- all_matched 汇总所有匹配。stable_tracking 仅汇总每段持续可见满 0.5 秒且为 tracking 的匹配，统计分母为 stable_eligible。中心误差取三维欧氏距离。两组半径分别按从小到大配对，radii_pair_m 取每对两个绝对误差的算术平均。
- switches_visible 统计同一持续可见时段的相邻有效匹配是否换号，跨越中间漏检继续比较。switches_including_returns 另包含完全遮挡后换号。recovery 对每段遮挡仅比较其前后相邻可见段，并给出第一帧重获匹配的延迟。长遮挡重建轨迹可以产生新 ID。
- primary_inconsistent 表示非空主输出不是当帧 tracks 中的任一完整对象。primary_missing_with_tracks 记录有轨迹但主输出为空的帧。primary_truth_changes 只统计相邻两帧主输出都能匹配真值时换车的次数，无指定主车时不能据此评判选车正确率。

该试验采用固定内参、理想垂直装甲板、简化外壳和暗背景。结果仅用于检验合成环境下的多目标关联和估计误差，无法代替实拍精度或复杂背景下的误检验收。
