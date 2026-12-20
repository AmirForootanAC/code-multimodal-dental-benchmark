"""
Round 2 Revision — Phase 3, Step 3.2 (R2-5):
Publication-Grade Comparative Visualization of All 7 Modality Configurations
for Supplementary Fig. S2 (300 DPI PNG + Vector PDF, CPU-only).

Inputs (pre-computed patient-cluster bootstrap 95% CIs from Phase 2 evaluation):
  - results/revision/phase2_evaluation/bootstrap_model_cis_all7.csv
  - results/revision/phase2_evaluation/bootstrap_per_label_cis_all7.csv

Outputs saved to:
  results/revision/round2_comparison_plot_v1/
    - Supplementary_Fig_S2_all7_comparison.png (300 DPI)
    - Supplementary_Fig_S2_all7_comparison.pdf (vector)
    - supplementary_fig_s2_source_summary.csv

Usage:
  python3 src/audit/revision_round2_comparison_plot_v1.py
  python3 src/audit/revision_round2_comparison_plot_v1.py --inference-mode matched_image
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd


def find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "results" / "revision" / "phase2_evaluation" / "bootstrap_model_cis_all7.csv").exists():
            return parent
    return here.parents[2]


PROJECT_ROOT = find_project_root()
PHASE2_DIR = PROJECT_ROOT / "results" / "revision" / "phase2_evaluation"
OUTPUT_DIR = PROJECT_ROOT / "results" / "revision" / "round2_comparison_plot_v1"

SCENARIO_ORDER = [
    "full_multimodal",
    "image_text",
    "text_xray",
    "text_only",
    "image_xray",
    "image_only",
    "xray_only",
]

SCENARIO_LABELS = {
    "full_multimodal": "Full Multimodal (P+R+T)",
    "image_text": "Photograph + Text (P+T)",
    "text_xray": "Radiograph + Text (R+T)",
    "text_only": "Clinical Text Only (T)",
    "image_xray": "Photo + Radiograph (P+R)",
    "image_only": "Photograph Only (P)",
    "xray_only": "Radiograph Only (R)",
}

SCENARIO_COLORS = {
    "full_multimodal": "#B91C1C",
    "image_text": "#D97706",
    "text_xray": "#EA580C",
    "text_only": "#0F766E",
    "image_xray": "#2563EB",
    "image_only": "#475569",
    "xray_only": "#64748B",
}

SCENARIO_MARKERS = {
    "full_multimodal": "D",
    "image_text": "o",
    "text_xray": "o",
    "text_only": "s",
    "image_xray": "^",
    "image_only": "v",
    "xray_only": "v",
}

AGG_METRICS = [
    ("macro_f1_05", "Macro-F1 (@0.5)"),
    ("micro_f1_05", "Micro-F1 (@0.5)"),
    ("macro_auroc", "Macro-AUROC"),
    ("macro_pr_auc", "Macro PR-AUC"),
    ("exact_match_05", "Exact Match (@0.5)"),
]

LABEL_ORDER = [
    "label_caries",
    "label_gingivitis",
    "label_malocclusion",
    "label_pulpitis",
    "label_tooth_loss",
    "label_tooth_structure_loss",
]

LABEL_SHORT = {
    "label_caries": "Caries",
    "label_gingivitis": "Gingivitis",
    "label_malocclusion": "Malocclusion",
    "label_pulpitis": "Pulpitis",
    "label_tooth_loss": "Tooth Loss",
    "label_tooth_structure_loss": "Tooth Struct. Loss",
}


def select_mode_rows(df: pd.DataFrame, inference_mode: str) -> pd.DataFrame:
    picked = []
    for scen in SCENARIO_ORDER:
        sub = df[df["scenario"] == scen]
        if sub.empty:
            raise ValueError(f"Scenario '{scen}' not found in CSV.")
        m = sub[sub["inference_mode"] == inference_mode]
        if m.empty and inference_mode == "matched_image" and scen == "text_only":
            m = sub[sub["inference_mode"] == "none"]
        if m.empty:
            raise ValueError(f"No rows for scenario='{scen}', inference_mode='{inference_mode}'.")
        picked.append(m)
    return pd.concat(picked, ignore_index=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate Supplementary Fig. S2 (7-model comparison with 95% CIs).")
    ap.add_argument(
        "--inference-mode",
        choices=["none", "matched_image"],
        default="none",
        help="Inference mode from bootstrap CSVs ('none' = uniform No-TTA [default]; 'matched_image' = TTA for image models).",
    )
    ap.add_argument("--dpi", type=int, default=300, help="Output PNG DPI (default: 300).")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    agg_raw = pd.read_csv(PHASE2_DIR / "bootstrap_model_cis_all7.csv")
    lbl_raw = pd.read_csv(PHASE2_DIR / "bootstrap_per_label_cis_all7.csv")

    print("=== VERIFICATION: KEY ROWS IN bootstrap_model_cis_all7.csv ===")
    check_cols = [
        "scenario", "inference_mode", "macro_f1_05_point", "micro_f1_05_point",
        "macro_auroc_point", "macro_pr_auc_point", "exact_match_05_point",
    ]
    print(
        agg_raw[agg_raw["scenario"].isin(["text_only", "full_multimodal", "image_text", "text_xray"])][check_cols]
        .to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    agg = select_mode_rows(agg_raw, args.inference_mode)
    lbl = select_mode_rows(lbl_raw, args.inference_mode)
    agg.to_csv(OUTPUT_DIR / "supplementary_fig_s2_source_summary.csv", index=False)

    print(f"\nPlotting mode: '{args.inference_mode}' ({len(agg)} scenarios, {len(lbl)} per-label rows)")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.8,
        "xtick.color": "#334155",
        "ytick.color": "#1E293B",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(14.8, 10.2), dpi=args.dpi, facecolor="white")
    outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.10, 1.0], hspace=0.34,
        left=0.185, right=0.945, top=0.865, bottom=0.095,
    )

    # ------------------------------------------------------------------
    # PANEL A: 5 Aligned Horizontal Dot-and-95%-CI Subplots
    # ------------------------------------------------------------------
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=outer[0], wspace=0.18)
    y_pos = np.arange(len(SCENARIO_ORDER))
    y_labels = [SCENARIO_LABELS[s] for s in SCENARIO_ORDER]

    to_row = agg[agg["scenario"] == "text_only"].iloc[0]
    ax_top_first = None

    for m_idx, (m_key, m_title) in enumerate(AGG_METRICS):
        ax = fig.add_subplot(gs_top[0, m_idx])
        if m_idx == 0:
            ax_top_first = ax
        pts = agg[f"{m_key}_point"].to_numpy(dtype=float)
        los = agg[f"{m_key}_ci_low"].to_numpy(dtype=float)
        his = agg[f"{m_key}_ci_high"].to_numpy(dtype=float)

        ax.axhspan(-0.42, 0.42, color="#FEF2F2", zorder=0)
        ax.axhspan(2.58, 3.42, color="#F0FDFA", zorder=0)
        ax.axhline(3.5, color="#CBD5E1", linestyle="-", linewidth=0.9, zorder=1)
        t_ref = float(to_row[f"{m_key}_point"])
        ax.axvline(t_ref, color="#0F766E", linestyle="--", linewidth=0.9, alpha=0.65, zorder=1)

        xmin = max(0.30, float(np.floor((los.min() - 0.04) * 20) / 20))
        xmax_data = float(his.max())
        x_span = max(0.22, xmax_data - xmin)
        xmax = min(1.09, xmax_data + 0.28 * x_span)
        if m_key == "macro_auroc":
            xmin = max(0.72, xmin)
            xmax = 1.07

        for idx_s, scen in enumerate(SCENARIO_ORDER):
            col = SCENARIO_COLORS[scen]
            mk = SCENARIO_MARKERS[scen]
            ms = 6.5 if scen == "full_multimodal" else 5.8
            lw = 2.0 if scen == "full_multimodal" else 1.5
            err_lo = max(0.0, pts[idx_s] - los[idx_s])
            err_hi = max(0.0, his[idx_s] - pts[idx_s])
            ax.errorbar(
                pts[idx_s], idx_s,
                xerr=[[err_lo], [err_hi]],
                fmt=mk, color=col, ecolor=col,
                elinewidth=lw, capsize=3.0, capthick=lw * 0.8,
                markersize=ms, markeredgecolor="white", markeredgewidth=0.6,
                zorder=4,
            )
            ax.text(
                his[idx_s] + 0.018 * (xmax - xmin), idx_s,
                f"{pts[idx_s]:.3f}",
                va="center", ha="left", fontsize=7.4,
                fontweight="bold" if scen == "full_multimodal" else "normal",
                color="#7F1D1D" if scen == "full_multimodal" else "#1E293B",
                zorder=5,
            )

        ax.set_xlim(xmin, xmax)
        ticks = [t for t in ax.get_xticks() if xmin - 1e-6 <= t <= 1.001]
        ax.set_xticks(ticks)
        ax.set_ylim(len(SCENARIO_ORDER) - 0.55, -0.55)
        ax.set_yticks(y_pos)
        if m_idx == 0:
            ax.set_yticklabels(y_labels, fontsize=8.6)
            for tick_i, lbl_txt in enumerate(ax.get_yticklabels()):
                if tick_i == 0:
                    lbl_txt.set_fontweight("bold")
                    lbl_txt.set_color("#991B1B")
                elif tick_i == 3:
                    lbl_txt.set_fontweight("bold")
                    lbl_txt.set_color("#0F766E")
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

        ax.set_title(m_title, fontsize=9.2, pad=8, color="#0F172A")
        ax.grid(axis="x", linestyle=":", alpha=0.55, color="#CBD5E1", zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", labelsize=7.8)

    # ------------------------------------------------------------------
    # PANEL B: Per-Diagnosis Test F1 (@0.5) Heatmap with 95% CIs
    # ------------------------------------------------------------------
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.0, 0.025], wspace=0.022)
    ax_h = fig.add_subplot(gs_bot[0, 0])
    ax_cb = fig.add_subplot(gs_bot[0, 1])

    mat_pt = np.zeros((len(SCENARIO_ORDER), len(LABEL_ORDER)), dtype=float)
    mat_lo = np.zeros_like(mat_pt)
    mat_hi = np.zeros_like(mat_pt)
    pos_counts = {}

    for r_i, scen in enumerate(SCENARIO_ORDER):
        for c_i, l_key in enumerate(LABEL_ORDER):
            sub = lbl[(lbl["scenario"] == scen) & (lbl["label"] == l_key)]
            if sub.empty:
                raise ValueError(f"Missing per-label row for {scen} / {l_key}")
            row = sub.iloc[0]
            mat_pt[r_i, c_i] = float(row["f1_05_point"])
            mat_lo[r_i, c_i] = float(row["f1_05_ci_low"])
            mat_hi[r_i, c_i] = float(row["f1_05_ci_high"])
            pos_counts[l_key] = int(row["test_positives"])

    im = ax_h.imshow(mat_pt, cmap="YlGnBu", aspect="auto", vmin=0.05, vmax=0.98)

    ax_h.set_xticks(np.arange(len(LABEL_ORDER) + 1) - 0.5, minor=True)
    ax_h.set_yticks(np.arange(len(SCENARIO_ORDER) + 1) - 0.5, minor=True)
    ax_h.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    ax_h.tick_params(which="minor", bottom=False, left=False)
    ax_h.axhline(3.5, color="#0F172A", linestyle="-", linewidth=1.4, zorder=5)

    best_per_col = np.argmax(mat_pt, axis=0)
    for r_i in range(len(SCENARIO_ORDER)):
        for c_i in range(len(LABEL_ORDER)):
            val = mat_pt[r_i, c_i]
            lo = mat_lo[r_i, c_i]
            hi = mat_hi[r_i, c_i]
            txt_col = "white" if val >= 0.58 else "#0F172A"
            is_best = (r_i == best_per_col[c_i])
            ax_h.text(
                c_i, r_i - 0.13,
                f"{val:.3f}" + ("*" if is_best else ""),
                ha="center", va="center", fontsize=8.8,
                fontweight="bold" if (is_best or r_i == 0) else "semibold",
                color=txt_col,
            )
            ax_h.text(
                c_i, r_i + 0.21,
                f"[{lo:.2f}–{hi:.2f}]",
                ha="center", va="center", fontsize=6.9,
                color="#E2E8F0" if val >= 0.58 else "#475569",
            )

    x_labels = [f"{LABEL_SHORT[l]}\n(n = {pos_counts[l]})" for l in LABEL_ORDER]
    ax_h.set_xticks(np.arange(len(LABEL_ORDER)))
    ax_h.set_xticklabels(x_labels, fontsize=8.8, color="#0F172A")
    ax_h.tick_params(axis="x", pad=5)
    ax_h.set_yticks(y_pos)
    ax_h.set_yticklabels(y_labels, fontsize=8.6)
    for tick_i, lbl_txt in enumerate(ax_h.get_yticklabels()):
        if tick_i == 0:
            lbl_txt.set_fontweight("bold")
            lbl_txt.set_color("#991B1B")
        elif tick_i == 3:
            lbl_txt.set_fontweight("bold")
            lbl_txt.set_color("#0F766E")

    cbar = fig.colorbar(im, cax=ax_cb)
    cbar.set_label("Per-Diagnosis Test F1 (@0.5)", fontsize=8.8, color="#0F172A", labelpad=8)
    cbar.ax.tick_params(labelsize=8.0)

    # Dynamically positioned headers (zero overlap)
    top_pos = ax_top_first.get_position()
    bot_pos = ax_h.get_position()

    fig.suptitle(
        "Supplementary Fig. S2. Comprehensive Performance Comparison Across All Seven Modality Configurations",
        fontsize=12.6, fontweight="bold", color="#0F172A", y=0.972,
    )
    fig.text(
        0.025, top_pos.y1 + 0.048,
        "A. Aggregate Test Performance with 95% Patient-Cluster Bootstrap CIs (Dashed Line = Clinical Text Only Baseline)",
        fontsize=10.3, fontweight="bold", color="#0F172A", va="bottom",
    )
    fig.text(
        0.025, bot_pos.y1 + 0.020,
        "B. Per-Diagnosis Test F1 (@0.5) Across All 7 Modality Configurations (Cells Show Point Estimate [95% CI]; * = Column Best)",
        fontsize=10.3, fontweight="bold", color="#0F172A", va="bottom",
    )

    mode_note = "No-TTA (uniform inference)" if args.inference_mode == "none" else "Matched Image TTA (No-TTA for Text-Only)"
    fig.text(
        0.5, 0.018,
        f"Test cohort: n = 633 visits (424 patients); patient-cluster bootstrap 95% confidence intervals (2,000 resamples); inference mode: {mode_note}.",
        ha="center", va="bottom", fontsize=8.2, color="#475569", style="italic",
    )

    suffix = "" if args.inference_mode == "none" else f"_{args.inference_mode}"
    out_png = OUTPUT_DIR / f"Supplementary_Fig_S2_all7_comparison{suffix}.png"
    out_pdf = OUTPUT_DIR / f"Supplementary_Fig_S2_all7_comparison{suffix}.pdf"
    fig.savefig(out_png, dpi=args.dpi, facecolor="white")
    fig.savefig(out_pdf, facecolor="white")
    plt.close(fig)

    print(f"\n[DONE] Saved publication figures:")
    print(f"  - {out_png} ({out_png.stat().st_size / 1024:.1f} KB)")
    print(f"  - {out_pdf} ({out_pdf.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
