#!/usr/bin/env python3
"""Independent metric auditor and Markdown/LaTeX report generator for TokenGeo (v2 canonical)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional


def load_json_opt(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def fmt_pair(m: Optional[Dict[str, Any]]) -> str:
    if not m:
        return "Pending"
    return f"{m['R@1']:.2f} / {m['AP']:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    ev = args.eval_dir
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    consolidated: Dict[str, Any] = {}
    lines = [
        "# TokenGeo Canonical Reproduction Audit Report (v2: Natural-Sort + Ref0 + C4)",
        "",
        "## 1. Table 2: SUES-200 Bidirectional Retrieval (80 clean test locations, C4 search)",
        "",
        "| Altitude | D→S Raw Patch (R@1/AP) | D→S TokenGeo (R@1/AP) | D→S 95% CI | S→D Raw Patch (R@1/AP) | S→D TokenGeo (R@1/AP) | S→D 95% CI |",
        "|---|---|---|---|---|---|---|",
    ]

    sues_summary = {}
    for alt in (150, 200, 250, 300):
        d2s = load_json_opt(ev / f"sues200_{alt}m_d2s_c4" / "summary.json")
        s2d = load_json_opt(ev / f"sues200_{alt}m_s2d_c4" / "summary.json")
        sues_summary[str(alt)] = {"d2s": d2s, "s2d": s2d}
        d2s_raw = d2s["metrics"]["raw_dense"] if d2s else None
        d2s_tg = d2s["metrics"]["dtf_full"] if d2s else None
        s2d_raw = s2d["metrics"]["raw_dense"] if s2d else None
        s2d_tg = s2d["metrics"]["dtf_full"] if s2d else None
        d2s_ci = f"[{d2s_tg['R@1_ci95']['ci95_low']:.2f}, {d2s_tg['R@1_ci95']['ci95_high']:.2f}]" if (d2s_tg and "R@1_ci95" in d2s_tg) else "-"
        s2d_ci = f"[{s2d_tg['R@1_ci95']['ci95_low']:.2f}, {s2d_tg['R@1_ci95']['ci95_high']:.2f}]" if (s2d_tg and "R@1_ci95" in s2d_tg) else "-"
        lines.append(
            f"| {alt}m | {fmt_pair(d2s_raw)} | **{fmt_pair(d2s_tg)}** | {d2s_ci} | "
            f"{fmt_pair(s2d_raw)} | **{fmt_pair(s2d_tg)}** | {s2d_ci} |"
        )
    consolidated["sues200"] = sues_summary

    lines += [
        "",
        "## 2. Table 1 & Table 5: University-1652 Bidirectional & Full Factorial Ablation (701 × 951, FoV=0.55)",
        "",
        "| Setting / Module | D→S R@1/AP (FoV=0.55) | D→S R@1/AP (FoV=1.00) | S→D R@1/AP (FoV=0.55) |",
        "|---|---|---|---|",
    ]
    u_d2s_14 = load_json_opt(ev / "u1652_d2s_14f_d3b_fov055" / "summary.json")
    u_d2s_14_f1 = load_json_opt(ev / "u1652_d2s_14f_d3b_fov100" / "summary.json")
    u_s2d_14 = load_json_opt(ev / "u1652_s2d_14f_d3b_fov055" / "summary.json")
    u_d2s_1 = load_json_opt(ev / "u1652_d2s_1f_d3b_fov055" / "summary.json")
    u_s2d_1 = load_json_opt(ev / "u1652_s2d_1f_d3b_fov055" / "summary.json")
    consolidated["u1652"] = {
        "d2s_14f_fov055": u_d2s_14, "d2s_14f_fov100": u_d2s_14_f1,
        "s2d_14f_fov055": u_s2d_14, "d2s_1f_fov055": u_d2s_1, "s2d_1f_fov055": u_s2d_1,
    }

    order = [
        ("global_patch", "Global Pooling (Patch Mean)"),
        ("global_cls", "Global Pooling (CLS)"),
        ("raw_dense", "Raw Patch Matching (B)"),
        ("raw_rcv", "Raw + RCV"),
        ("raw_ndc", "Raw + NDC"),
        ("raw_full", "Raw + RCV + NDC"),
        ("dtf_dense", "DTF Matching"),
        ("dtf_rcv", "DTF + RCV"),
        ("dtf_ndc", "DTF + NDC"),
        ("dtf_full", "TokenGeo (DTF + RCV + NDC)"),
    ]
    lines.append("| **14-Frame BEV** | | | |")
    for key, disp in order:
        dm = u_d2s_14["metrics"].get(key) if u_d2s_14 else None
        dm1 = u_d2s_14_f1["metrics"].get(key) if u_d2s_14_f1 else None
        sm = u_s2d_14["metrics"].get(key) if u_s2d_14 else None
        lines.append(f"| {disp} | {fmt_pair(dm)} | {fmt_pair(dm1)} | {fmt_pair(sm)} |")

    lines.append("| **1-Frame BEV** | | | |")
    for key, disp in order:
        dm = u_d2s_1["metrics"].get(key) if u_d2s_1 else None
        sm = u_s2d_1["metrics"].get(key) if u_s2d_1 else None
        lines.append(f"| {disp} | {fmt_pair(dm)} | - | {fmt_pair(sm)} |")

    # UAV-VisLoc Table 4
    visloc = load_json_opt(ev / "uav_visloc_site04_uav_c4" / "summary.json")
    consolidated["uav_visloc_site04"] = visloc
    lines += ["", "## 3. Table 4: UAV-VisLoc Site04 (201 queries × 3,420 tiles, C4 search)", ""]
    if visloc:
        lines.append("| Method | R@1 (%) | AP (%) | Dis@1 Mean (m) | Median (m) | P90 (m) | SR@25m | SR@50m | SR@100m | SR@500m |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for m, r in visloc["metrics"].items():
            lines.append(
                f"| `{m}` | {r['R@1']:.2f} | {r['AP']:.2f} | {r['Dis@1_mean_m']:.2f} | {r['Dis@1_median_m']:.1f} | "
                f"{r['Dis@1_p90_m']:.1f} | {r['SR@25m']:.2f} | {r['SR@50m']:.2f} | {r['SR@100m']:.2f} | {r['SR@500m']:.2f} |"
            )
    else:
        lines.append("- Pending")

    # FoV Study
    fov = load_json_opt(ev / "u1652_d2s_14f_fov_study.json")
    consolidated["u1652_fov_study"] = fov
    lines += ["", "## 4. University-1652 14F BEV FoV & Zero-Shot Adaptive Support Crop Study", ""]
    if fov:
        lines.append("| FoV Strategy | Raw Patch (R@1/AP) | TokenGeo (R@1/AP) |")
        lines.append("|---|---|---|")
        for k, v in fov.items():
            lines.append(f"| `{k}` | {fmt_pair(v.get('raw_dense'))} | **{fmt_pair(v.get('dtf_full'))}** |")
    else:
        lines.append("- Pending")

    # Rebuttal Controls
    lines += ["", "## 5. Rebuttal Controlled Comparisons & Sensitivity Sweeps", ""]
    for title, fname, key in [
        ("U1652 BEV14 DINOv2-B (FoV=0.55)", "u1652_d2s_14f_d2b_fov055/summary.json", "dtf_full"),
        ("U1652 RAW14 No-BEV DINOv3-B", "u1652_d2s_raw14f_d3b/summary.json", "dtf_full"),
        ("U1652 RAW14 No-BEV DINOv2-B", "u1652_d2s_raw14f_d2b/summary.json", "dtf_full"),
        ("U1652 AnyLoc DINOv3-B (BEV14)", "u1652_anyloc_d3b_bev14f.json", None),
        ("U1652 AnyLoc DINOv3-B (RAW14)", "u1652_anyloc_d3b_raw14f.json", None),
        ("U1652 Rho & Sigma Sweep", "u1652_d2s_14f_rho_sigma_sweep.json", "sweep"),
        ("U1652 8-Angle Rotation & C4", "u1652_d2s_14f_rotation_8angle.json", "rot"),
        ("RTX 4090D Runtime Benchmark", "runtime_benchmark_4090d.json", "time"),
    ]:
        obj = load_json_opt(ev / fname)
        consolidated[title] = obj
        if not obj:
            lines.append(f"- **{title}**: `PENDING`")
        elif key == "dtf_full":
            m = obj["metrics"]["dtf_full"]
            r = obj["metrics"]["raw_dense"]
            lines.append(f"- **{title}**: Raw=`{fmt_pair(r)}` | TokenGeo=**`{fmt_pair(m)}`**")
        elif key is None:
            m = obj["metrics"]
            lines.append(f"- **{title}**: **`{fmt_pair(m)}`**")
        elif key == "rot":
            c4 = obj["search_protocols"]["c4_cardinal_full"]
            a0 = obj["per_angle"]["0"]
            lines.append(f"- **{title}**: 0°=`{a0['dtf_full_R@1']:.2f}/{a0['dtf_full_AP']:.2f}` | C4=`{c4['R@1']:.2f}/{c4['AP']:.2f}` | peak@0°={obj['positive_pair_peak_at_0deg']['count']}/{obj['positive_pair_peak_at_0deg']['total']}")
        elif key == "time":
            e2e = obj["end_to_end_sum_sec"]
            lines.append(f"- **{title}**: 1F=`{e2e['single_frame']}s`, 14F=`{e2e['multi_frame_14f']}s`")
        else:
            lines.append(f"- **{title}**: `DONE`")

    (out / "REPRODUCED_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "reproduced_summary.json").write_text(json.dumps(consolidated, indent=2), encoding="utf-8")
    print(f"[OK] Audit report exported -> {out / 'REPRODUCED_RESULTS.md'}")


if __name__ == "__main__":
    main()
