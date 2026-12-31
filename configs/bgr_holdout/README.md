# BGR 补充留出集

按 `experiments/extension.md` 预登记的 45、54、62、68、69 号完整来源制作。这 5 段原属开发池，保留时尚未用于本轮算法开发、标注或验收。与首次 BGR 及补充 Bayer 留出集的来源互斥。旧 Python 基线已接触各源前 24 帧，抽帧时全部排除。各源来自同一组官方拍摄，无法排除场景相关性。

- 原片和衍生视频仅供战队研发与备赛参考，详见 [官方说明](https://bbs.robomaster.com/wiki/20204847/2320889?source=7)。
- 以原片解码顺序从 0 开始计数。若原片共 N 帧，取 `24 + floor((2k+1)(N−24)/20)` 作为新帧 k 对应的原始帧号，k 从 0 到 9。每源独立封装为 `videos/<name>.avi`，标注在 `labels/<name>.json`。原片摘要、解码方式、新旧帧号、各帧 BGR 字节摘要见 `frames.json`。
- FFmpeg 4.4.2 顺序解码 4K HEVC Main 10 原片，按原始帧号选择图像。45 号因驱动同步报错使用 CPU 重解，其余四源使用 VAAPI 和 P010 转平面 10 位 YUV。统一转 BGR24 后以 OpenCV 4.5.4 INTER_AREA 缩至 1280×720。FFV1 无损封装后重新解码，逐帧核对 BGR 字节摘要。1 fps 仅为封装设置，离散帧不可用于时延、吞吐或连续跟踪评估。
- A1 独立查看无检测叠加的画面与局部放大图，再逐框复核。按发光边中心线估计轴对齐外接框，坐标顺序为 x0、y0、x1、y1。类别和阵营据图判断。50 帧有 75 块可辨板和 19 处难以辨读的侧板区域，后者记入 `ignore`。这些框由 AI 助手目视估计，未经人工校准，不能用于评估真实角点误差。
- 画面仅覆盖约 3 m 的红 1、红 7、蓝 3、蓝 7。启用前先冻结待测版本和评估规则，并在本目录执行 `sha256sum -c SHA256SUMS`。这里只做预登记版本的一次性补测，不能用来调参、筛选版本或与首次验收合并统计。

若需复现抽帧，在工程根目录指定独立输出目录。默认使用 CPU 解码。启用 Intel VAAPI 需能访问 `/dev/dri/renderD128` 并添加 `--vaapi`。不同编解码器或驱动版本可能影响字节摘要。

```bash
python3 <补充集路径>/tools/extract.py --catalog reports/official_verified.json --raw data/official/raw --output /tmp/rebuilt-bgr-frames --vaapi
```
