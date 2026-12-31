# 从源码复现 E11 与 E20

以下 Bash 命令连续执行。起点为交付仓库根目录，旁边保留原始 `../RM27_HL/`。脚本会写同名结果，先克隆到新的同级目录，保留原验收记录。需要完整 Git 历史、CMake ≥ 3.16、C++17、OpenCV 4 开发库与 Python 绑定、NumPy、FFV1、FFmpeg、ffprobe、HEVC 解码和 libx264 编码。CPU 编号按本机设置，换机请先检查拓扑。

开发与验证集可以复测两个版本。原始留出集只按 E11 的历史协议重放。E20 的补充盲测另行记录，两个验收样本不能合并。

## 1. 数据与 Python 基线

```bash
set -euo pipefail
git clone --local . ../RM27_HL_Replay
cd ../RM27_HL_Replay
mkdir -p data results/python_original reports
if [[ -x ../.work/a1/usr/bin/ffmpeg ]]; then
  export PATH="$PWD/../.work/a1/usr/bin:$PATH"
  export LD_LIBRARY_PATH="$PWD/../.work/a1/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
(cd data && python3 -B ../../RM27_HL/run.py --example --no-video --out ../results/python_original)
python3 scripts/prepare.py ../RM27_HL
python3 scripts/baseline.py
python3 tools/official.py --ids 6 8 11 16 20 21 29 31 38 46 56 60 63
python3 tools/official.py --split val
PYTHONPATH=tools python3 -c 'from devset import pack; pack("dev", False)'
python3 scripts/python_compare.py
```

基线自校验红 3 原片。旧 `dev.json`、`test.json` 均来自红 3，全部归入开发。查看 `results/python_original/` 的 `bench.json`（L1/L2 前 200 帧剖析及三轮长测）与 `compare.json`（全片、逐板和小目标）。官方数据只用于战队研发与备赛。已有视频可复用同名 MP4 和 JSON，用相同的 `--ids` 或 `--split` 加 `--check` 校验，另比对 [官方副本摘要](official_verified.json)。转码不同可能影响像素。详见 [数据说明](data.md)。

**帧号修正**　旧实验曾用随机 seek，个别解码位置可能偏移。复核所有版本时固定使用交付版 `tools/devset.py`，每源从第 0 帧按序 grab 到目标帧，写入 `data/seq/`。旧 `data/*_pack.avi`、历史 JSONL 或只重算分数都无法修复错帧。若更换视频副本，先移走旧 `data/seq/` 再生成。帧包只用于质量评估。

## 2. 分开构建两个冻结版本

按标签提取编译输入，其余评估脚本均用交付版。历史 E11 使用 `build/` 与 `results/final/`。交付 E20 使用 `build-release/` 与 `results/release/`。

```bash
for tag in rm27-frozen-e11 rm27-frozen-release; do
  bin=build
  if [[ "$tag" == rm27-frozen-release ]]; then bin=build-release; fi
  src=$bin-source
  mkdir -p "$src"
  git rev-parse "$tag^{commit}"
  git archive "$tag" CMakeLists.txt cmake include src benchmarks/bench.cpp tools/video.cpp \
    tests/test_scan.cpp tests/test_detector.cpp tests/test_hik.cpp | tar -x -C "$src"
  cmake -S "$src" -B "$bin" -DCMAKE_BUILD_TYPE=Release -DRM27_NATIVE=ON -DRM27_LTO=ON
  cmake --build "$bin" -j2
  ctest --test-dir "$bin" --output-on-failure
done
python3 -B tests/test_metrics.py
python3 -B tests/test_dataset.py
```

两个提交摘要应分别以 `fe92ed0`、`eba064c` 开头。不要在两个构建目录之间复制二进制。

## 3. 开发集搜索与逐板比较

```bash
python3 tools/search.py --exe build/rm27_video --corners-dev --out results/search_replay.csv
for version in final release; do
  exe=build/rm27_video
  if [[ "$version" == release ]]; then exe=build-release/rm27_video; fi
  out=results/$version/replay
  mkdir -p "$out"
  for f in red-3.mp4 syn27.avi syn2701.avi; do
    stem=${f%.*}
    "$exe" "data/$f" "$out/$stem.jsonl"
    python3 tools/evaluate.py "data/$stem.json" "$out/$stem.jsonl" -o "$out/$stem.json"
  done
  for split in dev wide more val; do
    python3 tools/devset.py "$out" --split "$split" --exe "$exe"
    python3 tools/devset.py "$out" --split "$split" --exe "$exe" --bayer
  done
  python3 tools/devset.py "$out" --refs --exe "$exe"
done
```

自动搜索以 E11 为例，用红 3、官方开发框、开发角点和合成种子 27 枚举 480 组。角点表由 `tools/corners.py` 下载并校验。候选缓存与短测仅供初筛，入选参数须重跑完整检测链。搜索不会改写已冻结的程序。验证集用于既定选版与复核，禁止用测试集调参。

## 4. 正式基准与离线视频

先结束其他编译和转码任务，再依次运行。两个基准脚本分别生成 [E11 时延表](timing.md) 和 [E20 时延表](release-timing.md)。

```bash
taskset -c 2,4 bash scripts/accept_perf.sh
taskset -c 2,4 bash scripts/release_perf.sh build-release release
bash scripts/overlay.sh build results/final/media
python3 scripts/verify_media.py results/final/media
bash scripts/overlay.sh build-release results/release/media
python3 scripts/verify_media.py results/release/media
```

按 [基准说明](../benchmarks/README.md) 检查各自 `perf/` 下每轮 `total`。每组每轮预热 300 次、实测 10000 次，共 3 轮。E20 的 `.samples` 保存每次调用记录。Bayer 为 RGGB 仿真，中心 ROI 为 640×360。离线 `offline_total` 含解码与格式处理，海康采集和队列等待另需实机验证。单片命令为 `build-release/rm27_video input.mp4 output.jsonl --overlay output.mp4`。

## 5. 独立复核 E11 原始留出结果

**仅供冻结后的独立验收。** 原始逐帧预测齐全时直接运行最后两行。若新克隆缺少预测，先按 E11 的冻结二进制完整重放一次。测试结果不得用于筛选版本、修改参数或更改标注规则。

```bash
python3 tools/official.py --split test
python3 - <<'PY'
import hashlib, json
from pathlib import Path
for row in json.loads(Path('configs/test_manifest.json').read_text()):
    src = Path('data/official') / (row['stem']+'.mp4')
    if hashlib.sha256(src.read_bytes()).hexdigest() != row['sha256']:
        raise ValueError(f'转码与封存副本不符，无法逐像素复现 {src}')
PY
python3 scripts/batch.py test results/final/bgr --exe build/rm27_video
python3 tools/evaluate.py labels/test results/final/bgr -o results/final/test.json
python3 tools/audit_test.py configs/test_manifest.json labels/test results/final/bgr > results/final/audit.json
```

对比独立复核 `primary` 与评估 JSON 的 TP、FP、FN、定位匹配数及各比例。按置信度降序和外接框 IoU ≥ 0.5 一对一匹配，严格命中还需颜色和类别均正确。错类同时增加 FP 与 FN。分类正确率以定位匹配数为分母，严格召回率以审阅可辨板数为分母。用 `errors` 定位源和零基帧号，逐帧对照原画、标签与预测。整段视频输出次数不能代替逐板召回。

## 6. 附加压力与失败案例

```bash
python3 tools/synthetic_stress.py
if [[ ! -f data/negative/legacy_bars.mp4 ]]; then python3 tools/extra_negative.py; fi
for version in final release; do
  exe=build/rm27_video
  if [[ "$version" == release ]]; then exe=build-release/rm27_video; fi
  out=results/$version
  mkdir -p "$out/negative"
  "$exe" data/stress/stress.avi "$out/stress.jsonl"
  python3 tools/synthetic_stress.py --pred "$out/stress.jsonl" --report "$out/stress.json"
  "$exe" data/negative/legacy_bars.mp4 "$out/negative/legacy_bars.jsonl"
done
python3 tools/audit_checks.py > results/final/checks.json
python3 tools/failures.py
```

合成压力按场景单列，旧灯条视频另作负例。最后两行依赖第 5 节的完整原始预测。E11 失败图见 `results/final/failures/`，仅供本地研发复核。

## 7. 逐版复测与长片计时

在前面克隆的副本操作。历史实现按提交解出，统一用顺序解码脚本。开发结果单独写入 build-history，避免覆盖原始记录。E14 为已知失败的候选，依然保留计时以便诊断。E01 在后续实测中采用了 Bayer 颜色别名修复提交。脚本接受任意已有实验编号。重算历史前沿时，ledger 读取仓库中保存的汇总值。

```bash
CPU=8 bash scripts/replay_experiments.sh E{01..20}
python3 scripts/ledger.py
python3 scripts/select_supplement.py
taskset -c 2,4 bash scripts/long_perf.sh build-release release
python3 benchmarks/verify_samples.py results/release/perf/*.csv
python3 benchmarks/analyze.py results/release/perf/*.csv > reports/release-timing.md
taskset -c 2 python3 -B scripts/fit_ab.py
```

## 8. 补充盲测的离线复核

本机已有原始预测和只读包，直接用以下命令复算，保留封存计分。补充源编号和分组以 [Bayer 协议](../experiments/bayer.md) 与 [BGR 协议](../experiments/extension.md) 为准。两者来自官方同一批次，不能与首次 8 源混算。

```bash
python3 tools/evaluate.py labels/bgr_holdout results/bgr_holdout/E20
python3 tools/evaluate.py labels/bayer_holdout results/bayer_holdout/E17
python3 tools/box_sensitivity.py
python3 tools/supplement_failures.py
```

干净克隆需另行复建只读帧包及预测。下列步骤限复现，不能回流到训练、搜索或阈值修改。FFV1 重封装的文件摘要可能随软件环境变化，应按原图解码后的 BGR 像素摘要另行比对。保持原封存清单不变。若没有相同环境，无法逐字节复原观测条件。

```bash
python3 tools/official.py --ids 25 44 45 54 62 65 68 69 70 --keep-raw
for kind in bgr bayer;do
  key=${kind}_holdout
  python3 "configs/$key/tools/extract.py" --catalog reports/official_verified.json --raw data/official/raw --output "data/$key" --vaapi
  cp -r "labels/$key" "data/$key/"
done
```

使用原封存包时在目录中执行 `sha256sum -c SHA256SUMS`。新提取包若摘要与原包完全一致，可复制 configs 内对应的 README.md、tools、frames.json 和 SHA256SUMS，按 `python3 scripts/supplement.py bgr E20-copy build-release/rm27_video` 另存结果。若需精确重建 E17，按第 2 节从 rm27-frozen-bayer 标签编译。工具拒绝覆盖已有测评。原始媒体、标注证据图、逐帧预测和单次耗时保存在本机，Git 只含代码、自建标注、清单与汇总。
