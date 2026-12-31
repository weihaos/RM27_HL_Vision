#!/usr/bin/env python3
"""Summarize rm27_bench CSV. Keep offline, simulated Bayer and ROI results distinct."""
import argparse
import csv
from collections import defaultdict

KEYS = "tag video mode format area team threads width height roi_x roi_y roi_w roi_h pool".split()
STAGES = "preprocess candidates geometry refine classify postprocess".split()


def assess(key, rows):
    """Apply latency budgets separately to each 720p round, never to pooled data alone."""
    if key["mode"] != "detect":
        return "离线"
    if (key["width"], key["height"]) != ("1280", "720"):
        return "非 720p"
    if len(rows) < 3 or any(int(r["calls"]) < 10000 or int(r["warmup"]) < 300 for r in rows):
        return "仅诊断"
    budget = {"p50_ms": 0.3}
    if key["area"] == "full":
        if key["team"] == "both":
            budget = {"p50_ms": 1.0, "p95_ms": 1.5, "p99_ms": 2.0}
        else:
            budget = {"p50_ms": 0.7}
    missed = [k.split("_")[0] for k, limit in budget.items() if any(float(r[k]) > limit for r in rows)]
    return "超 " + "/".join(missed) if missed else "达标"


def summarize(path):
    groups = defaultdict(dict)
    with open(path, newline="", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            k = tuple(r[col] for col in KEYS)
            group = groups[k]
            index = r["round"], r["stage"]
            if index in group:
                raise ValueError(f"{path} has duplicate rows for {k} {index}")
            group[index] = r
    if not groups:
        raise ValueError(f"no data in {path}")

    print(f"\n### {path}\n")
    print("耗时单位为 ms。Δ50 为各轮 P50 的极差。热点占比为最慢检测阶段均值除以检测总均值。")
    print("离线行含读取与格式准备。Bayer 行使用 BGR 视频模拟的 RGGB 阵列。\n")
    print("|版本与输入|模式|区域|颜色|线程|调用|均值|P50|P95|P99|最大|Δ50|FPS|检测热点|逐轮耗时|")
    print("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for values, rows in groups.items():
        key = dict(zip(KEYS, values))
        mode = key["mode"]
        metric = "total" if mode == "detect" else "offline_total"
        rounds = [r for (j, stage), r in rows.items() if j != "all" and stage == metric]
        total = rows["all", metric]
        if sum(int(r["calls"]) for r in rounds) != int(total["calls"]):
            raise ValueError(f"missing rounds for {values}")
        p50s = [float(r["p50_ms"]) for r in rounds]
        profile = {s: float(rows["all", s]["mean_ms"]) for s in STAGES}
        hotspot = max(profile, key=profile.get)
        share = profile[hotspot] / float(rows["all", "total"]["mean_ms"])
        timings = [f"{float(total[k + '_ms']):.4f}" for k in ("mean", "p50", "p95", "p99", "max")]
        source = f"{key['tag']} {key['video']}".replace("|", r"\|").replace("\n", " ")
        fmt = "BGR8" if key["format"] == "bgr" else "模拟 BayerRG8"
        area = f"{key['area']} {key['roi_w']}×{key['roi_h']}"
        fields = [
            source, f"{mode} {fmt}", area, key["team"], key["threads"], total["calls"], *timings,
            f"{max(p50s) - min(p50s):.4f}", f"{float(total['throughput_fps']):.1f}",
            f"{hotspot} {share:.1%}", assess(key, rounds)
        ]
        print("|" + "|".join(fields) + "|")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+")
    print("# 本机基准\n\n检测模式按 CSV 的 pool 列循环读取连续帧。常规矩阵使用开头 96 帧，long 文件使用全部帧。P50、P95、P99 由全部轮次原始样本合并计算，仅凭逐轮分位数无法精确重建。每轮预热 300 次，计时 10000 次，重复三轮。离线模式按顺序读完整视频并循环。")
    for path in parser.parse_args().csv:
        summarize(path)
