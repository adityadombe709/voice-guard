"""Stage 5: export a model bundle for the live system (backend/vsguard reads it).

MODE=paper (env VS_MODE, default): the paper's detector, refit with exactly the Stage 4 recipe from the
Stage 2 features. Writes RES/model_<version>/:
  detector.npz  mu, sd, w, b             logit = ((x - mu) / sd) . w + b   (x = XLS-R layer-6 mean+std, 2048-d)
  config.yaml   tau, lam, theta, prosody reference, risk weights, thresholds, context table, ...
  report.json   metrics the dashboard may show
  parity.npz    clip ids, window index and p for 20 test clips (backend parity test)
"""
import glob
import json
import os
import shutil

import numpy as np
import yaml

from common import RES
from stage4_experiments import (Head, cls_metrics, ema, eer, fit_temperature, load, sigmoid, stamp,
                                theta_from_dev)

MODE = os.environ.get("VS_MODE", "paper")
VERSION = os.environ.get("VS_MODEL_VERSION", "paper-v1")

RISK = {
    "weights": {"ws": 0.45, "wv": 0.30, "wp": 0.10, "wc": 0.15},
    "thresholds": [25, 50, 75],
    "beta": 10.0,
    "context": {"unknown_caller": 0.35, "request": {"none": 0.0, "info": 0.25, "otp": 0.8, "money": 1.0},
                "urgency_high": 0.3},
    "speech_ratio_min": 0.30,
    "win": 2.0,
    "hop": 0.5,
}


def main():
    for f in glob.glob("/kaggle/input/**/results/*", recursive=True):
        if os.path.isfile(f) and not (RES / os.path.basename(f)).exists():
            shutil.copy(f, RES / os.path.basename(f))
    ls = json.load(open(RES / "layer_search.json"))
    best, prop = ls["best"], ls["proposed"]
    K = best[prop]["feat"]
    layer = int(K.split("_L")[1])
    wd = next(r for r in ls["all"] if r["feat"] == K and r["val_eer"] == best[prop]["val_eer"])["wd"]
    stamp(f"mode={MODE} version={VERSION} feat={K} wd={wd}")

    mtr, Ftr = load("trainA", [K, "pros"])
    mva, Fva = load("valA", [K])
    mte, Fte = load("test_clean", [K])
    ytr, yva = mtr["y"].to_numpy(), mva["y"].to_numpy()
    clean_tr = (mtr["cond_name"] == "clean").to_numpy()

    H = Head("lr", wd).fit(Ftr[K], ytr)
    tau = fit_temperature(H.logit(Fva[K]), yva)

    mvs, Fvs = load("val_stream", [K, "pros"])
    pvs = sigmoid(H.logit(Fvs[K]) / tau)
    errs = {}
    for lam in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
        e = [((ema(g.sort_values("t")["p"].to_numpy(), lam) >= 0.5).astype(int) != g["y"].iloc[0]).mean()
             for _, g in mvs.assign(p=pvs).groupby("key", sort=False)]
        errs[lam] = float(np.mean(e))
    lam = min(errs, key=errs.get)

    th_lo, th_hi = theta_from_dev({})
    pros_tr = Ftr["pros"][clean_tr & (ytr == 0)]
    mu_p = pros_tr.mean(0)
    icov = np.linalg.inv(np.cov(pros_tr.T) + 1e-3 * np.eye(pros_tr.shape[1]))
    dv = Fvs["pros"][(mvs["y"] == 0).to_numpy()] - mu_p
    d_val = np.sqrt(np.einsum("ij,jk,ik->i", dv, icov, dv))
    delta = float(np.percentile(d_val, 95) / np.log(2))

    lin = H.net
    w = lin.weight.detach().cpu().numpy()[0].astype(np.float32)
    b = np.float32(lin.bias.detach().cpu().numpy()[0])

    out = RES / f"model_{VERSION}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "detector.npz", mu=H.mu.astype(np.float32), sd=H.sd.astype(np.float32), w=w, b=b)
    cfg = {"model_version": VERSION, "encoder": "facebook/wav2vec2-xls-r-300m", "layer": layer,
           "tau": round(float(tau), 6), "lam": float(lam), "theta_lo": float(th_lo), "theta_hi": float(th_hi),
           "prosody_mu": [float(v) for v in mu_p], "prosody_icov": [[float(v) for v in r] for r in icov],
           "delta": round(delta, 6), **RISK}
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    pte = sigmoid(H.logit(Fte[K]) / tau)
    r = cls_metrics(mte["y"], pte)
    report = {"model_version": VERSION, "mode": MODE, "feature": K, "weight_decay": wd,
              "tau": round(float(tau), 4), "lam": lam, "val_stream_window_error": {str(k): v for k, v in errs.items()},
              "fleurs_test_eer": round(eer(mte["y"], pte)[0], 3), "fleurs_test_fpr": r["fpr"],
              "fleurs_test_acc": r["acc"], "fleurs_test_windows": int(len(mte))}
    mlw, Flw = load("libri_win", [K])
    if mlw is not None:
        plw = sigmoid(H.logit(Flw[K]) / tau)
        gen = (mlw["y"] == 0).to_numpy()
        report["librispeech_specificity"] = round(100 * float((plw[gen] < 0.5).mean()), 2)
        report["librispeech_clone_recall"] = round(100 * float((plw[~gen] >= 0.5).mean()), 2)
    (out / "report.json").write_text(json.dumps(report, indent=1))

    rng = np.random.default_rng(0)
    picks = []
    for lab in ("real", "fake"):
        for lang in ("en", "hi", "mr"):
            ids = sorted(set(mte.loc[(mte["label"] == lab) & (mte["lang"] == lang), "clip"]))
            picks += list(rng.choice(ids, 4 if lang == "en" else 3, replace=False))
    sel = mte["clip"].isin(picks).to_numpy()
    np.savez(out / "parity.npz", clip=mte.loc[sel, "clip"].to_numpy().astype(str),
             win_idx=mte.loc[sel, "win_idx"].astype(int).to_numpy(), p=pte[sel].astype(np.float32))
    stamp("report " + json.dumps(report))


if __name__ == "__main__":
    main()
