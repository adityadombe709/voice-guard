"""Paper figures from RES/results.json + RES/curves.npz (light, runs locally).

Static print figures for a two-column IEEE paper: 3.4 in wide, 300 dpi, Times New Roman 8 pt labels.
Black and white only: series are told apart by fill/hatch (bars), line style and marker (lines),
never by colour alone; one measure per axis (no dual axes).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "results")
OUT = RES / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.load(open(RES / "results.json"))
C = dict(np.load(RES / "curves.npz", allow_pickle=True)) if (RES / "curves.npz").exists() else {}
INK, INK2, GRID = "black", "#555555", "#dddddd"
# bar series: (facecolor, hatch) -- solid black, white hatched, light grey
BAR = (("black", ""), ("white", "////"), ("#bbbbbb", ""))
# line series: (linestyle, marker, marker face) -- solid/filled, dashed/open, dotted/filled
LINE = (("-", "o", INK), ("--", "s", "white"), (":", "^", INK))
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "lines.linewidth": 1.2,
                     "hatch.linewidth": 0.6, "hatch.color": INK, "mathtext.fontset": "stix"})
W = 3.4
NAMES = {"clean_subset": "Clean", "noise20": "Noise 20 dB", "noise10": "Noise 10 dB", "noise5": "Noise 5 dB",
         "reverb": "Reverberation", "g711": "G.711", "g722": "G.722", "opus": "Opus 12 kb/s",
         "opus_loss5": "Opus + 5% loss", "g711_noise10": "G.711 + noise 10 dB", "amrnb": "AMR-NB"}


def fig_conditions():
    e3, na = R["E3_conditions"], R["E3_no_augmentation"]
    keys = [k for k in NAMES if k in e3 and k in na]
    y = np.arange(len(keys))[::-1]
    fig, ax = plt.subplots(figsize=(W, 0.22 * len(keys) + 0.7))
    h = 0.38
    ax.barh(y + h / 2, [e3[k]["eer"] for k in keys], h, color=BAR[0][0], label="With augmentation (proposed)", edgecolor=INK, linewidth=0.6)
    ax.barh(y - h / 2, [na[k]["eer"] for k in keys], h, color=BAR[1][0], hatch=BAR[1][1], label="Without augmentation", edgecolor=INK, linewidth=0.6)
    for yy, k in zip(y, keys):
        ax.text(e3[k]["eer"] + 0.3, yy + h / 2, f"{e3[k]['eer']:.1f}", va="center", fontsize=7, color=INK)
    ax.set_yticks(y, [NAMES[k] for k in keys])
    ax.set_xlabel("Window-level EER (%)  (lower is better)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, fontsize=7)
    fig.savefig(OUT / "fig_conditions.png")
    plt.close(fig)


def fig_window_length():
    e7 = R.get("E7_window_length", {})
    lat = {}
    for fn, name in (("latency_cpu_local.json", "Apple M4 CPU"), ("latency_mps_local.json", "Apple M4 GPU (MPS)"),
                     ("latency_cuda_kaggle.json", "NVIDIA T4 GPU")):
        if (RES / fn).exists():
            lat[name] = json.load(open(RES / fn))["windows"]
    Ls = [1, 2, 3, 4]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 1.55))
    a.plot(Ls, [e7.get(f"{L}s", {}).get("eer", np.nan) for L in Ls], "-o", color=INK, mfc=INK, ms=4, label="Window")
    a.plot(Ls, [e7.get(f"{L}s", {}).get("file", {}).get("eer", np.nan) for L in Ls], "--s", color=INK, mfc="white", ms=4, label="Utterance (EMA)")
    a.set_xlabel("Window length L (s)")
    a.set_ylabel("EER (%)")
    a.set_xticks(Ls)
    a.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1)
    for (name, d), (ls, mk, mf) in zip(lat.items(), LINE):
        b.plot(Ls, [d[f"{L}s"]["total"]["mean"] for L in Ls], ls=ls, marker=mk, mfc=mf, color=INK, ms=4, label=name)
    b.set_xlabel("Window length L (s)")
    b.set_ylabel("Processing time / window (ms)")
    b.set_xticks(Ls)
    b.legend(fontsize=6.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "fig_window_length.png")
    plt.close(fig)


def fig_timelines():
    e9 = R["E9_calls"]
    T, beta = np.array(e9["thresholds"]), e9["beta"]
    panels = [("G2_enrolled_risky", "Genuine enrolled caller, money request"), ("A1_clone_risky", "Cloned voice of enrolled caller, money request")]
    panels = [(k, t) for k, t in panels if f"call_clean_{k}" in C]
    if not panels:
        return
    fig, axs = plt.subplots(len(panels), 1, figsize=(W, 1.25 * len(panels) + 0.3), sharex=True)
    axs = np.atleast_1d(axs)
    for ax, (k, title) in zip(axs, panels):
        t, Rk, q, rs, rp = C[f"call_clean_{k}"]
        Tj = T - beta * 1.0  # these scenarios carry r_ctx = 1 (risky request)
        for th, lab in zip(Tj, ("Moderate", "High", "Critical")):
            ax.axhline(th, color=INK2, lw=0.6, ls=":")
            ax.text(1.01, th, lab, fontsize=6.5, color=INK, va="center", transform=ax.get_yaxis_transform())
        ax.plot(t, Rk, color=INK, lw=1.4, label="Risk score $R_k$")
        ax.plot(t, q, color=INK2, lw=1.0, ls="--", label="Smoothed $q_k$ (x100)")
        ax.set_ylim(0, 100)
        ax.set_ylabel("Score")
        ax.set_title(title, fontsize=8, loc="left", color=INK)
    axs[0].legend(fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 1.12), ncol=2)
    axs[-1].set_xlabel("Call time (s)")
    fig.tight_layout(h_pad=0.6)
    fig.savefig(OUT / "fig_timelines.png")
    plt.close(fig)


def fig_speaker():
    if "cos_target" not in C:
        return
    fig, ax = plt.subplots(figsize=(W, 1.5))
    bins = np.linspace(-0.3, 1.0, 53)
    ax.hist(C["cos_nontarget"], bins=bins, density=True, histtype="stepfilled", color="#cccccc", ec="#999999", lw=0.6,
            label="Different speaker")
    ax.hist(C["cos_target"], bins=bins, density=True, histtype="step", lw=1.3, color=INK, ls="-", label="Same speaker (genuine)")
    ax.hist(C["cos_spoof"], bins=bins, density=True, histtype="step", lw=1.3, color=INK, ls="--", label="XTTS clone of speaker")
    e8 = R["E8_speaker"]
    for th, lab in ((e8["theta_lo"], r"$\theta_{lo}$"), (e8["theta_hi"], r"$\theta_{hi}$")):
        ax.axvline(th, color=INK2, lw=0.7, ls=":")
        ax.text(th + 0.01, ax.get_ylim()[1] * 0.9, lab, fontsize=7.5, ha="left", color=INK)
    ax.set_xlabel("ECAPA cosine similarity to enrolled reference")
    ax.set_ylabel("Density")
    ax.legend(fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.6, columnspacing=0.7)
    fig.savefig(OUT / "fig_speaker.png")
    plt.close(fig)


def fig_ablation():
    ch = R["E9_calls"]["channels"]
    if "clean" not in ch:
        return
    cfg = list(ch["clean"])
    x = np.arange(len(cfg))
    fig, ax = plt.subplots(figsize=(W, 1.7))
    h = 0.27
    series = (("attack_detection_pct", BAR[0], "Attack calls alerted"),
              ("false_alarm_benign_genuine_pct", BAR[1], "Benign genuine calls alerted (false alarm)"),
              ("verification_prompt_genuine_risky_pct", BAR[2], "Genuine risky requests sent to verification"))
    for j, (key, (col, hatch), lab) in enumerate(series):
        vals = [ch["clean"][c][key] for c in cfg]
        xs = x + (j - 1) * h
        ax.bar(xs, vals, h, color=col, hatch=hatch, label=lab, edgecolor=INK, linewidth=0.6)
        for xx, v in zip(xs, vals):
            ax.text(xx, v + 1.5, f"{v:.0f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(x, [c.split(")")[0] + ")" for c in cfg])
    ax.set_ylabel("Calls (%)")
    ax.set_ylim(0, 115)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7, loc="lower center", ncol=1, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(OUT / "fig_ablation.png")
    plt.close(fig)


for f in (fig_conditions, fig_window_length, fig_timelines, fig_speaker, fig_ablation):
    try:
        f()
        print("ok", f.__name__)
    except Exception as e:
        print("FAILED", f.__name__, repr(e))
