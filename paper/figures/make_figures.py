#!/usr/bin/env python3
"""Generate 5 publication-quality vector PDF figures (+ 300-DPI PNG previews) for Codebook Relay v1.0.0.

Reads:
  - paper/analysis/v1_metrics.json

Writes:
  - paper/latex/figures/fig1_leaderboard_strata.pdf   (+ paper/figures/fig1_leaderboard_strata.png)
  - paper/latex/figures/fig2_bpe_symbol_tax.pdf       (+ paper/figures/fig2_bpe_symbol_tax.png)
  - paper/latex/figures/fig3_scaling_and_panel2.pdf   (+ paper/figures/fig3_scaling_and_panel2.png)
  - paper/latex/figures/fig4_slots_and_cap1000.pdf    (+ paper/figures/fig4_slots_and_cap1000.png)
  - paper/latex/figures/fig5_lofo_and_taxonomy.pdf    (+ paper/figures/fig5_lofo_and_taxonomy.png)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
METRICS_PATH = REPO_ROOT / "paper" / "analysis" / "v1_metrics.json"
PDF_DIR = REPO_ROOT / "paper" / "latex" / "figures"
PNG_DIR = REPO_ROOT / "paper" / "figures"

# Colorblind-safe Okabe-Ito inspired palette
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "skyblue": "#56B4E9",
    "yellow": "#F0E442",
    "slate": "#4B5563",
    "lightgray": "#E5E7EB",
    "dark": "#1F2937",
}

LAB_COLORS = {
    "google": PALETTE["blue"],
    "qwen": PALETTE["green"],
    "anthropic": PALETTE["vermilion"],
    "openai": PALETTE["orange"],
    "mistralai": PALETTE["purple"],
    "x-ai": PALETTE["skyblue"],
    "meta-llama": "#64748B",
    "z-ai": "#0F766E",
    "deepseek": "#7C3AED",
    "baseline": PALETTE["dark"],
}


def configure_style() -> None:
    mpl.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#374151",
        "axes.linewidth": 0.8,
        "grid.color": "#D1D5DB",
        "grid.linestyle": ":",
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = PDF_DIR / f"{stem}.pdf"
    png_path = PNG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_path.name} & {png_path.name}")


def lab_of(model_id: str) -> str:
    return model_id.split("/")[0]


def make_fig1(m: dict[str, Any]) -> None:
    """Fig 1: 15-model v1.0.0 leaderboard + RCR_valid markers + Core/Hidden/Naturalistic strata."""
    rows = m["leaderboard"]["sweep_15_models"]
    exp = m["leaderboard"]["expert_reference"]
    bl = m["baselines"]["live_baselines"]

    names = [r["short_name"] for r in rows]
    rcrs = np.array([r["rcr_mean"] for r in rows])
    lo = np.array([r["rcr_mean"] - r["rcr_ci95_low"] for r in rows])
    hi = np.array([r["rcr_ci95_high"] - r["rcr_mean"] for r in rows])
    colors = [LAB_COLORS.get(lab_of(r["model_id"]), PALETTE["slate"]) for r in rows]
    y = np.arange(len(rows))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.0, 6.4), sharey=True, gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.08}
    )

    # Panel A: Horizontal bars + 95% CI + RCR_valid hollow diamonds
    ax1.barh(y, rcrs, height=0.64, color=colors, alpha=0.84, edgecolor="none", zorder=2)
    ax1.errorbar(
        rcrs, y, xerr=[lo, hi], fmt="none", ecolor="#111827", elinewidth=1.1, capsize=2.5, zorder=3
    )

    # Hollow diamonds for cap/truncation violators
    violator_plotted = False
    for idx, r in enumerate(rows):
        if r["valid_runs"] < 5 and r["rcr_valid"] is not None:
            lbl = "Valid-run mean ($\\mathrm{RCR}_{\\mathrm{valid}}$)" if not violator_plotted else None
            ax1.scatter(
                r["rcr_valid"], idx, marker="D", s=46, facecolors="white",
                edgecolors="#111827", linewidths=1.3, zorder=5, label=lbl
            )
            ax1.text(
                r["rcr_valid"] + 0.025, idx - 0.20, f"{r['rcr_valid']:.3f} ({r['valid_runs']}/5)",
                va="center", ha="left", fontsize=7.5, color="#111827", fontweight="bold"
            )
            violator_plotted = True
        else:
            ax1.text(
                r["rcr_ci95_high"] + 0.018, idx, f"{r['rcr_mean']:.3f}",
                va="center", ha="left", fontsize=7.8, color="#1F2937"
            )

    # Reference lines
    refs = [
        (bl["plain_english"]["rcr"], "Plain (0.996)", "#6B7280", "--"),
        (bl["boilerplate_stripped"]["rcr"], "Boilerplate (1.079)", "#9CA3AF", ":"),
        (bl["shorthand_3line"]["rcr"], "3-Line Shorthand (1.241)", PALETTE["orange"], "-."),
        (exp["rcr_mean"], "Blind Expert Ref (1.481)", PALETTE["vermilion"], "--"),
    ]
    for xval, label, col, ls in refs:
        ax1.axvline(xval, color=col, linestyle=ls, linewidth=1.15, zorder=1, label=label)

    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{r['rank']}. {r['short_name']}" for r in rows])
    ax1.invert_yaxis()
    ax1.set_xlim(0.35, 1.72)
    ax1.set_xlabel("Repair-adjusted Compression Ratio (RCR, $\\lambda=1.5$, 5-run mean & 95% CI)")
    ax1.set_title("(a) v1.0.0 Leaderboard & Valid-Run Conditional Means")
    ax1.grid(axis="x", zorder=0)
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.50, -0.11), ncol=3,
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="#D1D5DB", fontsize=7.8
    )

    # Panel B: Core vs Hidden-Domain vs Naturalistic RCR
    core = np.array([r["in_domain_rcr"] for r in rows])
    hid = np.array([r["hidden_domain_rcr"] for r in rows])
    nat = np.array([r["naturalistic_rcr"] for r in rows])

    for idx in range(len(rows)):
        xmin = min(core[idx], hid[idx], nat[idx])
        xmax = max(core[idx], hid[idx], nat[idx])
        ax2.plot([xmin, xmax], [idx, idx], color="#9CA3AF", linewidth=1.3, zorder=1)

    ax2.scatter(core, y, color=PALETTE["blue"], s=42, marker="o", label="Core (n=50)", zorder=3)
    ax2.scatter(hid, y, color=PALETTE["green"], s=46, marker="^", label="Hidden-Domain (n=30)", zorder=4)
    ax2.scatter(nat, y, color=PALETTE["vermilion"], s=42, marker="s", label="Naturalistic (n=20)", zorder=3)
    ax2.axvline(1.0, color="#6B7280", linestyle="--", linewidth=1.0, zorder=0)
    ax2.set_xlim(0.55, 1.70)
    ax2.set_xlabel("Stratum RCR")
    ax2.set_title("(b) Stratum Generalization (Core / Hidden / Naturalistic)")
    ax2.grid(axis="x", zorder=0)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D1D5DB")

    save_fig(fig, "fig1_leaderboard_strata")


def make_fig2(m: dict[str, Any]) -> None:
    """Fig 2: ASCII Byte-RCR vs Decoder-Native BPE Token-RCR & BPE Symbol Tax."""
    rows = m["leaderboard"]["sweep_15_models"]
    exp = m["leaderboard"]["expert_reference"]
    bpe = m["bpe_symbol_tax"]
    qwen_m = bpe["tokenizers"]["qwen35_9b"]["models"]
    min_m = bpe["tokenizers"]["ministral_8b"]["models"]

    # Order: Expert Ref + 15 models sorted by Byte-RCR
    ordered_ids = [exp["model_id"]] + [r["model_id"] for r in rows]
    labels = [exp["short_name"]] + [r["short_name"] for r in rows]
    y = np.arange(len(ordered_ids))

    byte_vals = [bpe["byte_reference"][mid]["byte_rcr_all_runs"] for mid in ordered_ids]
    qwen_vals = [qwen_m[mid]["token_rcr"] for mid in ordered_ids]
    min_vals = [min_m[mid]["token_rcr"] for mid in ordered_ids]
    tax_vals = [qwen_m[mid]["bpe_tax_ratio"] for mid in ordered_ids]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.6, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.24}
    )

    # Panel A: Dumbbell Byte-RCR vs Qwen3.5-9B & Ministral-8B Token-RCR
    for i in range(len(ordered_ids)):
        lo_x = min(byte_vals[i], qwen_vals[i], min_vals[i])
        hi_x = max(byte_vals[i], qwen_vals[i], min_vals[i])
        ax1.plot([lo_x, hi_x], [i, i], color="#9CA3AF", linewidth=1.4, zorder=1)

    ax1.scatter(byte_vals, y, color=PALETTE["blue"], s=48, marker="o", label="ASCII Byte-RCR", zorder=4)
    ax1.scatter(qwen_vals, y, color=PALETTE["vermilion"], s=46, marker="s", label="Qwen3.5-9B Token-RCR", zorder=3)
    ax1.scatter(min_vals, y, color=PALETTE["orange"], s=48, marker="^", label="Ministral-8B Token-RCR", zorder=3)
    ax1.axvline(1.0, color="#4B5563", linestyle="--", linewidth=1.1, label="Plain English (1.00)")
    ax1.axhline(0.5, color="#D1D5DB", linestyle="-", linewidth=0.9)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0.42, 1.60)
    ax1.set_xlabel("Repair-adjusted Compression Ratio (Byte vs Decoder-Native BPE Token)")
    ax1.set_title("(a) Byte-RCR vs Decoder-Native BPE Token-RCR")
    ax1.grid(axis="x", zorder=0)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D1D5DB")

    # Panel B: Scatter Byte-RCR vs BPE Tax Ratio (Qwen3.5-9B)
    for mid, lbl, bx, tx in zip(ordered_ids, labels, byte_vals, tax_vals):
        col = LAB_COLORS.get(lab_of(mid), PALETTE["slate"])
        mk = "*" if mid == exp["model_id"] else "o"
        sz = 120 if mid == exp["model_id"] else 52
        ax2.scatter(bx, tx, color=col, marker=mk, s=sz, edgecolors="#111827", linewidths=0.5, zorder=4)

    # Selective non-overlapping annotations for key models
    annotate_offsets = {
        "baseline/expert_reference": (-10, 22),
        "google/gemini-4-neon": (-20, -24),
        "qwen/qwen4-max": (10, -20),
        "anthropic/claude-haiku-5.5": (-26, 20),
        "google/gemma-4-31b-it": (10, 4),
        "openai/gpt-6.3-astra": (10, -4),
        "anthropic/claude-opus-5.5": (-82, -10),
        "openai/gpt-6.2-sol": (-66, -12),
        "mistralai/mistral-large-4-0": (8, 6),
        "x-ai/grok-4.7": (8, 4),
        "z-ai/glm-5.4": (-54, 4),
        "deepseek/deepseek-v4-pro": (8, 2),
    }
    for mid, lbl, bx, tx in zip(ordered_ids, labels, byte_vals, tax_vals):
        if mid in annotate_offsets:
            dx, dy = annotate_offsets[mid]
            ax2.annotate(
                lbl, (bx, tx), xytext=(dx, dy), textcoords="offset points",
                fontsize=7.5, color="#1F2937",
                arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.6) if abs(dx) > 10 or abs(dy) > 10 else None,
            )

    ax2.set_xlim(0.58, 1.66)

    ax2.axhline(1.0, color="#6B7280", linestyle="--", linewidth=1.0)
    mean_tax = bpe["tokenizers"]["qwen35_9b"]["mean_bpe_tax_15models"]
    ax2.axhline(mean_tax, color=PALETTE["vermilion"], linestyle=":", linewidth=1.1, label=f"15-model mean tax ({mean_tax:.2f}x)")
    ax2.set_xlabel("ASCII Byte-RCR (All 5 Runs)")
    ax2.set_ylabel("BPE Symbol Tax Ratio  $(T_{\\mathrm{msg}}/T_{\\mathrm{eng}}) / (L/O)$")
    ax2.set_title("(b) BPE Fragmentation Tax (Qwen3.5-9B, Valid Runs)")
    ax2.grid(True, zorder=0)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D1D5DB")

    save_fig(fig, "fig2_bpe_symbol_tax")


def make_fig3(m: dict[str, Any]) -> None:
    """Fig 3: Within-family scaling curves & Full 15-model Primary vs Secondary Panel scatter."""
    sc = m["scaling_and_panel2"]
    oai = sc["openai_scaling"]
    ant = sc["anthropic_scaling"]
    comp = sc["all_15_comparison"]
    exp = sc["expert_reference"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.6, 5.3), gridspec_kw={"width_ratios": [1.0, 1.25], "wspace": 0.24}
    )

    # Panel A: Within-family scaling (Small -> Mid -> Flagship)
    tiers = np.array([0, 1, 2])
    ax1.plot(tiers, [x["p1_rcr"] for x in oai], marker="o", linestyle="--", color=PALETTE["orange"], lw=2.0, label="OpenAI — Panel 1 (8B–9B)")
    ax1.plot(tiers, [x["p2_rcr"] for x in oai], marker="o", linestyle="-", color=PALETTE["orange"], lw=2.3, label="OpenAI — Panel 2 (24B–35B)")
    ax1.plot(tiers, [x["p1_rcr"] for x in ant], marker="s", linestyle="--", color=PALETTE["vermilion"], lw=2.0, label="Anthropic — Panel 1 (8B–9B)")
    ax1.plot(tiers, [x["p2_rcr"] for x in ant], marker="s", linestyle="-", color=PALETTE["vermilion"], lw=2.3, label="Anthropic — Panel 2 (24B–35B)")

    # Direct annotations on key points (dynamically formatted from v1_metrics.json)
    ax1.annotate(f"Opus P1: {ant[2]['p1_rcr']:.3f}\n(Full-Rec {ant[2]['p1_full_rec']*100:.1f}%)", (2, ant[2]["p1_rcr"]), xytext=(-82, -28), textcoords="offset points",
                 fontsize=7.6, color=PALETTE["vermilion"], arrowprops=dict(arrowstyle="->", color=PALETTE["vermilion"], lw=0.9))
    ax1.annotate(f"Opus P2: {ant[2]['p2_rcr']:.3f} ({ant[2]['delta_rcr']:+.3f})\n(Full-Rec {ant[2]['p2_full_rec']*100:.1f}%)", (2, ant[2]["p2_rcr"]), xytext=(-102, 10), textcoords="offset points",
                 fontsize=7.6, fontweight="bold", color=PALETTE["vermilion"], arrowprops=dict(arrowstyle="->", color=PALETTE["vermilion"], lw=0.9))
    ax1.annotate(f"Haiku P1: {ant[0]['p1_rcr']:.3f}", (0, ant[0]["p1_rcr"]), xytext=(6, -12), textcoords="offset points", fontsize=7.5, color=PALETTE["vermilion"])
    ax1.annotate(f"Luna P1: {oai[0]['p1_rcr']:.3f}", (0, oai[0]["p1_rcr"]), xytext=(6, -12), textcoords="offset points", fontsize=7.5, color=PALETTE["orange"])
    ax1.annotate(f"Astra P2: {oai[2]['p2_rcr']:.3f}", (2, oai[2]["p2_rcr"]), xytext=(-98, -14), textcoords="offset points", fontsize=7.5, color=PALETTE["orange"])

    ax1.set_xticks(tiers)
    ax1.set_xticklabels(["Small Tier\n(Luna / Haiku)", "Mid Tier\n(Sol / Sonnet)", "Flagship Tier\n(Astra / Opus)"])
    ax1.set_ylim(0.86, 1.48)
    ax1.set_xlim(-0.2, 2.25)
    ax1.set_ylabel("Repair-adjusted Compression Ratio (RCR)")
    ax1.set_title("(a) Scaling: OpenAI Monotonic vs Anthropic Reversal")
    ax1.grid(True, zorder=0)
    ax1.legend(loc="lower right", handlelength=3.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D1D5DB")

    # Panel B: Full 15-model + Expert Primary vs Secondary scatter
    lims = [0.58, 1.62]
    ax2.plot(lims, lims, linestyle="--", color="#6B7280", lw=1.1, label="$y = x$ (no panel gain)", zorder=1)
    ax2.fill_between(lims, lims, [lims[1], lims[1]], color=PALETTE["green"], alpha=0.05, zorder=0)

    for r in comp:
        col = LAB_COLORS.get(lab_of(r["model_id"]), PALETTE["slate"])
        ax2.scatter(r["p1_rcr"], r["p2_rcr"], color=col, s=58, edgecolors="#111827", linewidths=0.6, zorder=4)

    ax2.scatter(exp["p1_rcr"], exp["p2_rcr"], color=PALETTE["dark"], marker="*", s=135, zorder=5, label="Blind Expert Ref")

    # Annotate key jumps & leaders (dynamically formatted from v1_metrics.json)
    p2_offsets = {
        "google/gemini-4-neon": (lambda r: f"Neon #1 ({r['p2_rcr']:.3f})", (-95, 6)),
        "anthropic/claude-opus-5.5": (lambda r: f"Opus ({r['delta_rcr']:+.3f})", (-82, 16)),
        "z-ai/glm-5.4": (lambda r: f"GLM-5.4 ({r['delta_rcr']:+.3f})", (-88, 12)),
        "mistralai/mistral-large-4-0": (lambda r: f"Mistral L4 ({r['delta_rcr']:+.3f})", (-52, 22)),
        "qwen/qwen4-max": (lambda r: "Qwen4-Max", (-42, 24)),
        "anthropic/claude-haiku-5.5": (lambda r: "Haiku", (14, -4)),
        "anthropic/claude-sonnet-5.5": (lambda r: f"Sonnet ({r['delta_rcr']:+.3f})", (-86, -16)),
        "google/gemma-4-31b-it": (lambda r: "Gemma 31B", (12, -16)),
        "deepseek/deepseek-v4-pro": (lambda r: "DeepSeek V4", (-16, 14)),
    }
    for r in comp:
        if r["model_id"] in p2_offsets:
            fn, (dx, dy) = p2_offsets[r["model_id"]]
            txt = fn(r)
            ax2.annotate(
                txt, (r["p1_rcr"], r["p2_rcr"]), xytext=(dx, dy), textcoords="offset points",
                fontsize=7.6, color="#1F2937",
                fontweight="bold" if "+" in txt or "#1" in txt else "normal",
                arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.7),
            )

    rho = sc["panel1_vs_panel2_rank_corr_15"]["spearman_rho"]
    ax2.text(
        0.04, 0.93, f"15-model Spearman $\\rho = {rho:.3f}$\nMean gain: $+{sc['mean_delta_rcr_15']:.3f}$ RCR",
        transform=ax2.transAxes, fontsize=8.2, va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D1D5DB", alpha=0.92),
    )

    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_xlabel("Primary Panel RCR (8B–9B / 26B-A4B)")
    ax2.set_ylabel("Secondary Panel RCR (24B–35B)")
    ax2.set_title("(b) Primary vs Secondary Panel RCR (Curse of Knowledge)")
    ax2.grid(True, zorder=0)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D1D5DB")

    save_fig(fig, "fig3_scaling_and_panel2")


def make_fig4(m: dict[str, Any]) -> None:
    """Fig 4: 16-slot accuracy heatmap + Design K 3,000 vs 1,000-char spec-cap ablation."""
    slot_p1 = m["slot_accuracy_primary"]
    rep_models = [
        ("baseline/expert_reference", "Expert Ref"),
        ("google/gemini-4-neon", "Gemini 4 Neon"),
        ("qwen/qwen4-max", "Qwen4-Max"),
        ("anthropic/claude-haiku-5.5", "Claude Haiku 5.5"),
        ("openai/gpt-6.3-astra", "GPT-6.3 Astra"),
        ("google/gemma-4-31b-it", "Gemma 4 31B"),
        ("anthropic/claude-sonnet-5.5", "Claude Sonnet 5.5"),
        ("anthropic/claude-opus-5.5", "Claude Opus 5.5"),
        ("openai/gpt-6.2-sol", "GPT-6.2 Sol"),
        ("z-ai/glm-5.4", "GLM-5.4"),
    ]

    all_slots = sorted(slot_p1[rep_models[0][0]].keys())
    # Sort slots from easiest (left) to hardest (right) by mean accuracy across the 9 non-expert models
    slot_order = sorted(
        all_slots,
        key=lambda s: float(np.mean([slot_p1[mid][s] for mid, _ in rep_models[1:]])),
        reverse=True,
    )

    mat = np.array([[slot_p1[mid][s] * 100.0 for s in slot_order] for mid, _ in rep_models])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.5), gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.22}
    )

    # Panel A: Heatmap
    im = ax1.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=45, vmax=100)
    ax1.set_xticks(np.arange(len(slot_order)))
    ax1.set_xticklabels(slot_order, rotation=42, ha="right", fontsize=8.0)
    ax1.set_yticks(np.arange(len(rep_models)))
    ax1.set_yticklabels([lbl for _, lbl in rep_models], fontsize=8.4)
    ax1.axhline(0.5, color="white", linewidth=2.0)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "white" if val >= 80 else "#111827"
            ax1.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=6.9, color=txt_col)

    cbar = fig.colorbar(im, ax=ax1, fraction=0.032, pad=0.02)
    cbar.set_label("Slot Accuracy (%)", fontsize=8.5)
    ax1.set_title("(a) 16-Slot Majority Accuracy Heatmap (Primary Panel)")

    # Panel B: Design K 3,000 vs 1,000-char Spec-Cap Ablation
    cap = m["spec_cap_1000_ablation"]["models"]
    cap_order = [
        ("google/gemini-4-neon", "Gemini 4\nNeon"),
        ("qwen/qwen4-max", "Qwen4-\nMax"),
        ("anthropic/claude-haiku-5.5", "Claude\nHaiku 5.5"),
        ("openai/gpt-6.3-astra", "GPT-6.3\nAstra"),
    ]
    x = np.arange(len(cap_order))
    w = 0.34
    r3 = [cap[mid]["cap_3000"]["rcr_mean"] for mid, _ in cap_order]
    r1 = [cap[mid]["cap_1000"]["rcr_mean"] for mid, _ in cap_order]
    f3 = [cap[mid]["cap_3000"]["full_recovery_rate"] * 100.0 for mid, _ in cap_order]
    f1 = [cap[mid]["cap_1000"]["full_recovery_rate"] * 100.0 for mid, _ in cap_order]

    b1 = ax2.bar(x - w / 2, r3, width=w, color=PALETTE["blue"], alpha=0.88, label="3,000-char Cap (RCR)")
    b2 = ax2.bar(x + w / 2, r1, width=w, color=PALETTE["orange"], alpha=0.88, label="1,000-char Cap (RCR)")

    for rect, val, fr in zip(b1, r3, f3):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.02, f"{val:.2f}\n({fr:.0f}%)",
                 ha="center", va="bottom", fontsize=7.2, color=PALETTE["blue"], fontweight="bold")
    for rect, val, fr in zip(b2, r1, f1):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.02, f"{val:.2f}\n({fr:.0f}%)",
                 ha="center", va="bottom", fontsize=7.2, color="#B45309", fontweight="bold")

    ax2.axhline(1.0, color="#6B7280", linestyle="--", linewidth=1.0, label="Plain English (1.00)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in cap_order])
    ax2.set_ylim(0.85, 1.66)
    ax2.set_ylabel("RCR  (bar labels show RCR & Full-Rec %)")
    ax2.set_title("(b) Design K: 3,000 vs 1,000-Char Spec Cap")
    ax2.grid(axis="y", zorder=0)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D1D5DB")

    save_fig(fig, "fig4_slots_and_cap1000")


def make_fig5(m: dict[str, Any]) -> None:
    """Fig 5: Symmetric 3-Lab LOFO Bias Audit & 75-Spec Notation Paradigm Breakdown."""
    lofo = m["symmetric_lofo_audit"]
    tax = m["spec_taxonomy_and_correlations"]["paradigm_summary"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.6, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.28}
    )

    # Panel A: Symmetric 3-Lab LOFO Own-Family Decoder-Centered Delta (Panel 1 & Panel 2)
    target_models = [
        ("google/gemini-4-neon", "Gemini 4 Neon\n(Google)"),
        ("google/gemma-4-31b-it", "Gemma 4 31B\n(Google)"),
        ("qwen/qwen4-max", "Qwen4-Max\n(Qwen)"),
        ("mistralai/mistral-large-4-0", "Mistral Large 4\n(Mistral)"),
    ]
    p1_map = {e["model_id"]: e for e in lofo["primary_panel"]["lab_models"]}
    p2_map = {e["model_id"]: e for e in lofo["secondary_panel"]["lab_models"]}

    x = np.arange(len(target_models))
    w = 0.34
    d1 = [p1_map[mid]["decoder_centered_own_minus_other"] for mid, _ in target_models]
    d2 = [p2_map[mid]["decoder_centered_own_minus_other"] for mid, _ in target_models]

    bars1 = ax1.bar(x - w / 2, d1, width=w, color=PALETTE["blue"], alpha=0.86, label="Panel 1 (8B–9B) Centered $\\Delta$")
    bars2 = ax1.bar(x + w / 2, d2, width=w, color=PALETTE["green"], alpha=0.86, label="Panel 2 (24B–35B) Centered $\\Delta$")

    for rect, val in zip(bars1, d1):
        va = "bottom" if val >= 0 else "top"
        off = 0.005 if val >= 0 else -0.006
        ax1.text(rect.get_x() + rect.get_width() / 2, val + off, f"{val:+.3f}", ha="center", va=va, fontsize=7.6)
    for rect, val in zip(bars2, d2):
        va = "bottom" if val >= 0 else "top"
        off = 0.005 if val >= 0 else -0.006
        ax1.text(rect.get_x() + rect.get_width() / 2, val + off, f"{val:+.3f}", ha="center", va=va, fontsize=7.6)

    ax1.axhline(0.0, color="#111827", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in target_models], fontsize=8.3)
    ax1.set_ylabel("Decoder-Centered Own-Family Advantage ($\\Delta$ RCR)")
    ax1.set_title("(a) Symmetric 3-Lab LOFO Own-Family Bias Audit")
    ymin = min(min(d1), min(d2)) - 0.045
    ymax = max(max(d1), max(d2)) + 0.045
    ax1.set_ylim(ymin, ymax)
    ax1.grid(axis="y", zorder=0)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#D1D5DB")

    # Panel B: 75-Spec Notation Paradigm Performance & Panel-2 Gain
    p_order = [
        ("hybrid_pipe_sigil", "Hybrid Pipe+Sigil"),
        ("positional_pipe_record", "Positional Pipe"),
        ("sigil_dsl", "Sigil DSL"),
        ("tagged_kv", "Tagged Key-Value"),
        ("telegraphic_freeform", "Telegraphic Freeform"),
    ]
    present = [(k, lbl) for k, lbl in p_order if k in tax]
    yp = np.arange(len(present))
    p1_means = [tax[k]["mean_rcr"] for k, _ in present]
    p2_means = [tax[k]["mean_rcr"] + (tax[k]["mean_panel2_delta_rcr"] or 0.0) for k, _ in present]
    counts = [tax[k]["count_runs"] for k, _ in present]
    p2_deltas = [tax[k]["mean_panel2_delta_rcr"] or 0.0 for k, _ in present]

    h = 0.34
    ax2.barh(yp - h / 2, p1_means, height=h, color=PALETTE["blue"], alpha=0.86, label="Primary Panel (8B–9B)")
    ax2.barh(yp + h / 2, p2_means, height=h, color=PALETTE["vermilion"], alpha=0.84, label="Secondary Panel (24B–35B)")

    for i, (m1, m2, dp) in enumerate(zip(p1_means, p2_means, p2_deltas)):
        ax2.text(m1 + 0.015, i - h / 2, f"{m1:.3f}", va="center", ha="left", fontsize=7.8, color=PALETTE["blue"])
        ax2.text(m2 + 0.015, i + h / 2, f"{m2:.3f} ({dp:+.3f})", va="center", ha="left", fontsize=7.8,
                 color=PALETTE["vermilion"], fontweight="bold")

    ax2.axvline(1.0, color="#6B7280", linestyle="--", linewidth=1.0)
    ax2.set_yticks(yp)
    ax2.set_yticklabels([f"{lbl}\n(n={n})" for (_, lbl), n in zip(present, counts)], fontsize=8.3)
    ax2.invert_yaxis()
    ax2.set_xlim(0.50, 1.92)
    ax2.set_xlabel("Mean RCR Across Valid Completed Runs")
    ax2.set_title("(b) Notation Paradigm Performance & Panel-2 Gain")
    ax2.grid(axis="x", zorder=0)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D1D5DB")

    save_fig(fig, "fig5_lofo_and_taxonomy")


def main() -> None:
    configure_style()
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        metrics = json.load(f)

    make_fig1(metrics)
    make_fig2(metrics)
    make_fig3(metrics)
    make_fig4(metrics)
    make_fig5(metrics)
    print("All 5 figures generated successfully.")


if __name__ == "__main__":
    main()
