"""Stage 4: every experiment reported in the paper, computed from stage 2/3 features.

Writes RES/results.json (all numbers) and RES/curves.npz (raw curves for figures).
Sections: E1 data, E2 front-ends, E3 conditions, E4 generators/LOGO, E5 calibration,
E6 temporal smoothing, E7 window length, E8 speaker verification + spoof trials,
E9 risk engine on simulated calls (ablation), E10 ASVspoof 2019 LA / In-the-Wild.
"""
import glob
import json
import os
import shutil
import time

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score, roc_curve

from common import DATA, IN_ROOTS, RES, resolve

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT, CURVES = {}, {}
torch.manual_seed(0)
np.random.seed(0)


# ------------------------------------------------------------------ helpers
def fset(name):
    p = resolve(f"features/{name}")
    return p if (p / "meta.csv").exists() else None


def load(name, keys):
    d = fset(name)
    if d is None:
        return None, None
    m = pd.read_csv(d / "meta.csv", keep_default_na=False, dtype=str)
    m["t"] = m["t"].astype(float)
    m["y"] = (m["label"] == "fake").astype(int) if "label" in m else 0
    F = {}
    for k in keys:
        if (d / f"{k}.npy").exists():
            F[k] = np.load(d / f"{k}.npy").astype(np.float32)
    return m, F


def eer(y, s):
    y, s = np.asarray(y), np.asarray(s)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    fpr, tpr, thr = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2 * 100), float(thr[i])


def cls_metrics(y, p, thr=0.5):
    y, p = np.asarray(y), np.asarray(p)
    yh = (p >= thr).astype(int)
    tp, tn = int(((yh == 1) & (y == 1)).sum()), int(((yh == 0) & (y == 0)).sum())
    fp, fn = int(((yh == 1) & (y == 0)).sum()), int(((yh == 0) & (y == 1)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    out = dict(n=int(len(y)), acc=100 * (tp + tn) / max(1, len(y)), prec=100 * prec, rec=100 * rec,
               f1=100 * 2 * prec * rec / max(1e-9, prec + rec), fpr=100 * fp / max(1, fp + tn),
               eer=eer(y, p)[0], tp=tp, tn=tn, fp=fp, fn=fn)
    out["auc"] = float(roc_auc_score(y, p) * 100) if len(np.unique(y)) > 1 else float("nan")
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items()}


class Head:
    """Standardise + linear (logistic regression) or 1-hidden-layer MLP, trained on GPU."""

    def __init__(self, kind="lr", wd=1e-3, epochs=300):
        self.kind, self.wd, self.epochs = kind, wd, epochs

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        A = torch.tensor((X - self.mu) / self.sd, device=DEV)
        t = torch.tensor(y, device=DEV, dtype=torch.float32)
        d = A.shape[1]
        self.net = (torch.nn.Linear(d, 1) if self.kind == "lr" else
                    torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(d, 256), torch.nn.ReLU(),
                                        torch.nn.Dropout(0.2), torch.nn.Linear(256, 1))).to(DEV)
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-2 if self.kind == "lr" else 1e-3, weight_decay=self.wd)
        pos = t.mean().clamp(0.05, 0.95)
        wts = torch.where(t > 0, 0.5 / pos, 0.5 / (1 - pos))  # class-balanced
        n = len(A)
        for ep in range(self.epochs if self.kind == "lr" else 40):
            self.net.train()
            idx = torch.arange(n, device=DEV) if self.kind == "lr" else torch.randperm(n, device=DEV)
            for b in range(0, n, n if self.kind == "lr" else 256):
                j = idx[b:b + (n if self.kind == "lr" else 256)]
                opt.zero_grad()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(self.net(A[j]).squeeze(1), t[j], weight=wts[j])
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    def logit(self, X):
        with torch.no_grad():
            return self.net(torch.tensor((X - self.mu) / self.sd, device=DEV)).squeeze(1).cpu().numpy()


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def fit_temperature(z, y):
    nll = lambda lt: float(np.mean(np.logaddexp(0, -z / np.exp(lt)) * y + np.logaddexp(0, z / np.exp(lt)) * (1 - y)))  # noqa
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 4), method="bounded").x))


def ece(y, p, bins=15):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p > a) & (p <= b)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e * 100)


def ema(p, lam):
    q, out = p[0], []
    for x in p:
        q = lam * x + (1 - lam) * q
        out.append(q)
    return np.asarray(out)


def per_file(m, p, lam):
    """File-level decision: EMA over the clip's windows in time order, final q."""
    rows = []
    for key, g in m.assign(p=p).groupby("key", sort=False):
        g = g.sort_values("t")
        rows.append((g["y"].iloc[0], ema(g["p"].to_numpy(), lam)[-1], g["lang"].iloc[0] if "lang" in g else "",
                     g["gen"].iloc[0] if "gen" in g else ""))
    return pd.DataFrame(rows, columns=["y", "q", "lang", "gen"])


def stamp(msg, t0=time.time()):
    print(f"[{(time.time() - t0) / 60:5.1f} min] {msg}", flush=True)


# ------------------------------------------------------------------ main
def main():
    for f in glob.glob("/kaggle/input/**/results/*", recursive=True):
        if not (RES / os.path.basename(f)).exists():
            shutil.copy(f, RES / os.path.basename(f))
    ls = json.load(open(RES / "layer_search.json"))
    best, prop = ls["best"], ls["proposed"]
    K = best[prop]["feat"]
    feats = ["hand", "pros", "ecapa", best["w2v2"]["feat"], best["xlsr"]["feat"]]
    OUT["setup"] = {"proposed_backbone": prop, "proposed_feat": K, "best": best,
                    "layer_search": ls["all"], "device": DEV}
    if os.path.exists(RES / "dataset_stats.json"):
        OUT["E1_dataset"] = json.load(open(RES / "dataset_stats.json"))
    stamp(f"proposed {K}")

    mtr, Ftr = load("trainA", feats)
    mva, Fva = load("valA", feats)
    mte, Fte = load("test_clean", feats)
    ytr, yva = mtr["y"].to_numpy(), mva["y"].to_numpy()
    clean_tr = (mtr["cond_name"] == "clean").to_numpy()

    def wd(feat):
        return next(r for r in ls["all"] if r["feat"] == feat and r["val_eer"] == best[feat.split("_L")[0]]["val_eer"])["wd"]

    # ---------------- main detector (proposed, LR head, trained with augmentation)
    H = Head("lr", wd(K)).fit(Ftr[K], ytr)
    zva = H.logit(Fva[K])
    tau = fit_temperature(zva, yva)
    lam_grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]

    # E6: choose lambda on streaming validation clips
    mvs, Fvs = load("val_stream", [K, "pros"])
    pvs = sigmoid(H.logit(Fvs[K]) / tau)
    e6 = []
    for lam in lam_grid:
        err, ttd = [], []
        for _, g in mvs.assign(p=pvs).groupby("key", sort=False):
            g = g.sort_values("t")
            q = ema(g["p"].to_numpy(), lam)
            yy = g["y"].iloc[0]
            wrong = (q >= 0.5).astype(int) != yy
            err.append(wrong.mean())
            # time until the decision is correct and stays correct
            k = len(wrong) - np.argmax(wrong[::-1] == 1) if wrong.any() else 0
            ttd.append(2.0 + 0.5 * k if k < len(wrong) else np.nan)
        e6.append({"lambda": lam, "window_error": round(100 * float(np.mean(err)), 2),
                   "time_to_stable_decision_s": round(float(np.nanmedian(ttd)), 2),
                   "never_correct_pct": round(100 * float(np.mean(np.isnan(ttd))), 2)})
    lam = min(e6, key=lambda r: r["window_error"])["lambda"]
    OUT["E6_smoothing"] = {"grid": e6, "lambda": lam, "tau": round(tau, 3)}
    stamp(f"tau={tau:.3f} lambda={lam}")

    def evaluate(m, F, head=H, key=K, t=tau):
        p = sigmoid(head.logit(F[key]) / t)
        r = cls_metrics(m["y"], p)
        pf = per_file(m, p, lam)
        r["file"] = cls_metrics(pf["y"], pf["q"])
        return r, p, pf

    # ---------------- E3: conditions (proposed head) + augmentation ablation
    Hn = Head("lr", wd(K)).fit(Ftr[K][clean_tr], ytr[clean_tr])
    zn = Hn.logit(Fva[K])
    taun = fit_temperature(zn, yva)
    e3, curves = {}, {}
    r, p, pf = evaluate(mte, Fte)
    e3["clean_all"] = r
    curves["clean"] = (mte["y"].to_numpy(), p)
    for lang in ("en", "hi", "mr"):
        mk = (mte["lang"] == lang).to_numpy()
        e3[f"clean_{lang}"] = cls_metrics(mte["y"][mk], p[mk]) | {"file": cls_metrics(*[pf[pf.lang == lang][c] for c in ("y", "q")])}
    unseen = (mte["gen"].isin(["human", "gtts"])).to_numpy()
    e3["unseen_generator_gtts"] = cls_metrics(mte["y"][unseen], p[unseen])
    seen = ~(mte["gen"] == "gtts").to_numpy()
    e3["seen_generators"] = cls_metrics(mte["y"][seen], p[seen])
    no_aug = {"clean_all": cls_metrics(mte["y"], sigmoid(Hn.logit(Fte[K]) / taun))}
    all_sets = sorted({n for r in [DATA, *IN_ROOTS] if (r / "features").is_dir() for n in os.listdir(r / "features")})
    cond_names = [n[5:] for n in all_sets if n.startswith("test_") and not n.startswith("test_clean")]
    print("degraded conditions:", cond_names, flush=True)
    clip_S = None
    for cn in cond_names:
        m, F = load(f"test_{cn}", feats)
        if m is None:
            continue
        clip_S = set(m["clip"]) if clip_S is None else clip_S
        r, p, _ = evaluate(m, F)
        e3[cn] = r
        curves[cn] = (m["y"].to_numpy(), p)
        no_aug[cn] = cls_metrics(m["y"], sigmoid(Hn.logit(F[K]) / taun))
    # clean reference on the same stratified subset used for degraded conditions
    sub = mte["clip"].isin(clip_S or set()).to_numpy()
    e3["clean_subset"] = cls_metrics(mte["y"][sub], sigmoid(H.logit(Fte[K][sub]) / tau))
    no_aug["clean_subset"] = cls_metrics(mte["y"][sub], sigmoid(Hn.logit(Fte[K][sub]) / taun))
    OUT["E3_conditions"] = e3
    OUT["E3_no_augmentation"] = no_aug
    for k, (yy, pp) in curves.items():
        fpr, tpr, _ = roc_curve(yy, pp)
        CURVES[f"roc_{k}"] = np.stack([fpr, tpr])
    stamp("E3 done")

    # ---------------- E2: front-end comparison
    e2 = {}
    deg = [c for c in cond_names if fset(f"test_{c}")]
    for name, feat, kind in (("Handcrafted (MFCC+spectral)", "hand", "lr"), (f"wav2vec2-base L{best['w2v2']['feat'].split('_L')[1]}", best["w2v2"]["feat"], "lr"),
                             (f"XLS-R 300M L{best['xlsr']['feat'].split('_L')[1]}", best["xlsr"]["feat"], "lr"),
                             (f"{'XLS-R 300M' if prop == 'xlsr' else 'wav2vec2-base'} + MLP head", K, "mlp")):
        h = Head(kind, wd(feat) if kind == "lr" else 1e-4).fit(Ftr[feat], ytr)
        t = fit_temperature(h.logit(Fva[feat]), yva)
        rr = {"val_eer": eer(yva, h.logit(Fva[feat]))[0]}
        pt = sigmoid(h.logit(Fte[feat]) / t)
        rr["test_clean"] = cls_metrics(mte["y"], pt)
        rr["test_clean_file_acc"] = cls_metrics(*[per_file(mte, pt, lam)[c] for c in ("y", "q")])["acc"]
        de = []
        for c in deg:
            m, F = load(f"test_{c}", [feat])
            de.append(eer(m["y"], h.logit(F[feat]))[0])
        rr["degraded_mean_eer"] = round(float(np.mean(de)), 2) if de else None
        rr["dim"] = int(Ftr[feat].shape[1])
        e2[name] = rr
        stamp(f"E2 {name}: {rr['test_clean']['eer']}")
    OUT["E2_frontends"] = e2

    # ---------------- E4: generators + leave-one-generator-out
    e4 = {"recall_by_generator": {}, "logo": {}}
    p = sigmoid(H.logit(Fte[K]) / tau)
    for g in sorted(mte["gen"].unique()):
        mk = (mte["gen"] == g).to_numpy()
        key = "specificity_human" if g == "human" else g
        e4["recall_by_generator"][key] = {"window": round(100 * float(((p[mk] >= .5) == (g != "human")).mean()), 2),
                                          "n_windows": int(mk.sum())}
    en_edge = ((mte["gen"] == "edge") & (mte["lang"] == "en")).to_numpy()
    e4["recall_by_generator"]["edge_en_unseen_voices"] = {"window": round(100 * float((p[en_edge] >= .5).mean()), 2),
                                                          "n_windows": int(en_edge.sum())}
    for g in ("edge", "mms", "xtts"):
        keep = ~((mtr["gen"] == g).to_numpy())
        h = Head("lr", wd(K)).fit(Ftr[K][keep], ytr[keep])
        t = fit_temperature(h.logit(Fva[K][~(mva["gen"] == g).to_numpy()]), yva[~(mva["gen"] == g).to_numpy()])
        mk = mte["gen"].isin(["human", g]).to_numpy()
        pl = sigmoid(h.logit(Fte[K][mk]) / t)
        e4["logo"][g] = {"held_out": cls_metrics(mte["y"][mk], pl),
                         "in_training": cls_metrics(mte["y"][mk], p[mk])}
    OUT["E4_generators"] = e4
    stamp("E4 done")

    # ---------------- E5: calibration
    zt = H.logit(Fte[K])
    yt = mte["y"].to_numpy()
    OUT["E5_calibration"] = {"tau": round(tau, 3),
                             "before": {"ece": round(ece(yt, sigmoid(zt)), 2), "brier": round(float(np.mean((sigmoid(zt) - yt) ** 2)), 4),
                                        "nll": round(float(np.mean(np.logaddexp(0, -zt) * yt + np.logaddexp(0, zt) * (1 - yt))), 4)},
                             "after": {"ece": round(ece(yt, sigmoid(zt / tau)), 2), "brier": round(float(np.mean((sigmoid(zt / tau) - yt) ** 2)), 4),
                                       "nll": round(float(np.mean(np.logaddexp(0, -zt / tau) * yt + np.logaddexp(0, zt / tau) * (1 - yt))), 4)}}
    bins = np.linspace(0, 1, 11)
    for tag, pp in (("before", sigmoid(zt)), ("after", sigmoid(zt / tau))):
        idx = np.clip(np.digitize(pp, bins) - 1, 0, 9)
        CURVES[f"reliab_{tag}"] = np.array([[pp[idx == i].mean() if (idx == i).any() else np.nan for i in range(10)],
                                            [yt[idx == i].mean() if (idx == i).any() else np.nan for i in range(10)],
                                            [(idx == i).sum() for i in range(10)]])
    CURVES["scores_test_clean"] = np.stack([yt, sigmoid(zt / tau)])

    # ---------------- E7: window length
    e7 = {}
    for L in (1, 2, 3, 4):
        tr_name, va_name = (f"trainA_L{L}", f"valA_L{L}") if L != 2 else ("trainA_L2half", "valA")
        mtrL, FtrL = load(tr_name, [K])
        mvaL, FvaL = load(va_name, [K])
        if L == 2:
            mteL, FteL = mte[sub].reset_index(drop=True), {K: Fte[K][sub]}
        else:
            mteL, FteL = load(f"test_clean_L{L}", [K])
        if mtrL is None or mteL is None:
            continue
        h = Head("lr", wd(K)).fit(FtrL[K], mtrL["y"].to_numpy())
        t = fit_temperature(h.logit(FvaL[K]), mvaL["y"].to_numpy())
        pp = sigmoid(h.logit(FteL[K]) / t)
        e7[f"{L}s"] = cls_metrics(mteL["y"], pp) | {"file": cls_metrics(*[per_file(mteL, pp, lam)[c] for c in ("y", "q")])}
    OUT["E7_window_length"] = e7
    stamp("E7 done")

    # ---------------- E8: speaker verification + spoof trials
    lu = pd.read_csv(fset("libri_utt") / "meta.csv", keep_default_na=False, dtype=str)
    Eu = np.load(fset("libri_utt") / "ecapa.npy")
    mlw, Flw = load("libri_win", [K, "ecapa"])
    p_lw = sigmoid(H.logit(Flw[K]) / tau)
    p_utt = mlw.assign(p=p_lw).groupby("clip")["p"].mean().to_dict()
    refs, enrol_ids = {}, set()
    for spk, g in lu[lu.label == "real"].groupby("speaker", sort=False):
        ids = g.index[:3]
        enrol_ids |= set(g["id"].iloc[:3])
        e = Eu[ids].mean(0)
        refs[spk] = e / np.linalg.norm(e)
    trials = []
    for i, r in lu.iterrows():
        if r["id"] in enrol_ids:
            continue
        for spk, ref in refs.items():
            kind = ("target" if r["label"] == "real" else "spoof") if r["speaker"] == spk else (
                "nontarget" if r["label"] == "real" else None)
            if kind:
                trials.append((kind, float(Eu[i] @ ref), p_utt.get(r["id"], np.nan)))
    tdf = pd.DataFrame(trials, columns=["kind", "cos", "p"])
    tdf["fused"] = tdf["cos"] * (1 - tdf["p"])

    def two(a, b, col):
        s = pd.concat([tdf[tdf.kind == a][col], tdf[tdf.kind == b][col]])
        y = np.r_[np.ones((tdf.kind == a).sum()), np.zeros((tdf.kind == b).sum())]
        return round(eer(y, s.to_numpy())[0], 2)

    e8 = {"n_trials": tdf.kind.value_counts().to_dict(), "speakers": len(refs)}
    for col, nm in (("cos", "ECAPA only"), ("fused", "ECAPA x (1 - p_synthetic)")):
        sasv = tdf.assign(t=(tdf.kind == "target").astype(int))
        e8[nm] = {"SV_EER": two("target", "nontarget", col), "SPF_EER": two("target", "spoof", col),
                  "SASV_EER": round(eer(sasv["t"], sasv[col])[0], 2)}
    e8["detector only"] = {"SPF_EER": two("target", "spoof", "p") if False else
                           round(eer((tdf[tdf.kind != "nontarget"].kind == "spoof").astype(int), tdf[tdf.kind != "nontarget"]["p"])[0], 2)}
    e8["mean_cos"] = tdf.groupby("kind")["cos"].mean().round(3).to_dict()
    gen_lw = (mlw["label"] == "real").to_numpy()
    e8["detector_specificity_librispeech_genuine_windows_pct"] = round(100 * float((p_lw[gen_lw] < 0.5).mean()), 2)
    e8["detector_recall_librispeech_clone_windows_pct"] = round(100 * float((p_lw[~gen_lw] >= 0.5).mean()), 2)
    e8["detector_eer_librispeech_windows"] = round(eer((~gen_lw).astype(int), p_lw)[0], 2)
    # spoof acceptance at the ECAPA EER threshold (how many clones pass speaker verification)
    _, thr = eer(np.r_[np.ones((tdf.kind == "target").sum()), np.zeros((tdf.kind == "nontarget").sum())],
                 np.r_[tdf[tdf.kind == "target"].cos, tdf[tdf.kind == "nontarget"].cos])
    e8["clone_acceptance_at_SV_EER_threshold_pct"] = round(100 * float((tdf[tdf.kind == "spoof"].cos >= thr).mean()), 2)
    # 2-second window-level SV
    wl = []
    for spk, ref in refs.items():
        mk = (mlw["speaker"] == spk).to_numpy() & ~mlw["clip"].isin(enrol_ids).to_numpy()
        s = Flw["ecapa"] @ ref
        for kind, sel in (("target", mk & (mlw["label"] == "real").to_numpy()),
                          ("spoof", mk & (mlw["label"] == "fake").to_numpy()),
                          ("nontarget", ~(mlw["speaker"] == spk).to_numpy() & (mlw["label"] == "real").to_numpy())):
            wl += [(kind, x) for x in s[sel]]
    wdf = pd.DataFrame(wl, columns=["kind", "cos"])
    e8["window_2s_SV_EER"] = round(eer((wdf[wdf.kind != "spoof"].kind == "target").astype(int), wdf[wdf.kind != "spoof"].cos)[0], 2)
    for k in ("target", "nontarget", "spoof"):
        CURVES[f"cos_{k}"] = tdf[tdf.kind == k].cos.to_numpy()
    # theta calibration on LibriSpeech dev-clean speakers (disjoint from the evaluation speakers)
    if fset("libridev_utt") is None:  # smoke test only
        th_lo, th_hi = 0.25, 0.55
        e8["theta_lo"], e8["theta_hi"], e8["theta_source"] = th_lo, th_hi, "default (no dev speakers)"
        OUT["E8_speaker"] = e8
    else:
        th_lo, th_hi = theta_from_dev(e8)
        # SASV using the paper's own fusion (Eq. 4 + Eq. 6 with w_s, w_v only): higher = more likely genuine target
        rs_u = np.clip((th_hi - tdf["cos"]) / (th_hi - th_lo), 0, 1)
        tdf["risk"] = -(0.45 * tdf["p"] + 0.30 * rs_u)
        sasv = tdf.assign(t=(tdf.kind == "target").astype(int))
        e8["Risk fusion (Eq. 6, w_s & w_v)"] = {"SV_EER": two("target", "nontarget", "risk"),
                                                "SPF_EER": two("target", "spoof", "risk"),
                                                "SASV_EER": round(eer(sasv["t"], sasv["risk"])[0], 2)}
        OUT["E8_speaker"] = e8
    stamp("E8 done")
    e9_e10(H, tau, lam, K, Ftr, ytr, clean_tr, Fvs, mvs, refs, th_lo, th_hi, wd)


def theta_from_dev(e8):
    du = pd.read_csv(fset("libridev_utt") / "meta.csv", keep_default_na=False, dtype=str)
    Ed = np.load(fset("libridev_utt") / "ecapa.npy")
    mdw, Fdw = load("libridev_win", ["ecapa"])
    tgt, non = [], []
    for spk, g in du.groupby("speaker", sort=False):
        e = Ed[g.index[:3]].mean(0)
        e /= np.linalg.norm(e)
        s = Fdw["ecapa"] @ e
        ex = ~mdw["clip"].isin(set(g["id"].iloc[:3])).to_numpy()
        tgt += list(s[(mdw["speaker"] == spk).to_numpy() & ex])
        non += list(s[(mdw["speaker"] != spk).to_numpy()])
    if not tgt or not non:  # only possible in the tiny smoke test
        return 0.25, 0.55
    th_lo = float(np.percentile(non, 99))
    th_hi = max(float(np.percentile(tgt, 10)), th_lo + 0.05)
    e8["theta_lo"], e8["theta_hi"] = round(th_lo, 3), round(th_hi, 3)
    e8["theta_source"] = "LibriSpeech dev-clean: 99th pct non-target / 10th pct target 2-s window similarity"
    return th_lo, th_hi


def e9_e10(H, tau, lam, K, Ftr, ytr, clean_tr, Fvs, mvs, refs, th_lo, th_hi, wd):
    # ---------------- E9: risk engine on simulated calls
    calls = pd.read_csv(RES / "calls.csv", keep_default_na=False, dtype=str).set_index("call")
    pros_tr = Ftr["pros"][clean_tr & (ytr == 0)]
    mu_p, cov = pros_tr.mean(0), np.cov(pros_tr.T) + 1e-3 * np.eye(pros_tr.shape[1])
    icov = np.linalg.inv(cov)

    def dmah(P):
        d = P - mu_p
        return np.sqrt(np.einsum("ij,jk,ik->i", d, icov, d))

    d_val = dmah(Fvs["pros"][(mvs["y"] == 0).to_numpy()])
    delta = float(np.percentile(d_val, 95) / np.log(2))
    W = {"ws": 0.45, "wv": 0.30, "wp": 0.10, "wc": 0.15}
    T, beta = np.array([25, 50, 75]), 10.0
    REQ, URG, UNKNOWN = {"none": 0, "info": .25, "otp": .8, "money": 1.0}, {"low": 0, "high": .3}, .35

    def rctx(c):
        return min(1.0, UNKNOWN * (c["known"] == "0") + REQ[c["request"]] + URG[c["urgency"]])

    def level(R, Tj):
        return int(np.searchsorted(Tj, R, side="right"))  # 0 low .. 3 critical

    configs = {"(i) detector, per window": "i", "(ii) + temporal smoothing": "ii",
               "(iii) + speaker & prosody": "iii", "(iv) full system (+ context)": "iv"}
    e9 = {"weights": W, "thresholds": T.tolist(), "beta": beta, "delta": round(delta, 3), "lambda": lam,
          "theta": [round(th_lo, 3), round(th_hi, 3)], "channels": {}}
    for chan in ("clean", "g711"):
        mc, Fc = load(f"calls_{chan}", [K, "ecapa", "pros"])
        if mc is None:
            continue
        pc = sigmoid(H.logit(Fc[K]) / tau)
        rp_all = 1 - np.exp(-dmah(Fc["pros"]) / delta)
        res = {nm: [] for nm in configs}
        example = {}
        for call, g in mc.assign(p=pc, rp=rp_all, i=np.arange(len(mc))).groupby("call", sort=False):
            g = g.sort_values("t")
            c = calls.loc[call]
            p = g["p"].to_numpy()
            q = ema(p, lam)
            rc = rctx(c)
            if c["claimed"] in refs:
                S = Fc["ecapa"][g["i"].to_numpy()] @ refs[c["claimed"]]
                Sbar = np.cumsum(S) / np.arange(1, len(S) + 1)
                rs = np.clip((th_hi - Sbar) / (th_hi - th_lo), 0, 1)
            else:
                rs = None
            rp = g["rp"].to_numpy()
            tt = g["t"].to_numpy() + 2.0
            for nm, cfg in configs.items():
                if cfg == "i":
                    R, Tj = 100 * p, T
                elif cfg == "ii":
                    R, Tj = 100 * q, T
                else:
                    w = dict(W)
                    if rs is None:
                        w["wv"] = 0.0
                    if cfg == "iii":
                        w["wc"] = 0.0
                    tot = sum(w.values())
                    R = 100 * (w["ws"] * q + w["wv"] * (rs if rs is not None else 0) + w["wp"] * rp + w["wc"] * rc) / tot
                    Tj = T - beta * rc if cfg == "iv" else T
                lv = np.array([level(x, Tj) for x in R])
                hi = np.where(lv >= 2)[0]
                res[nm].append(dict(call=call, scenario=c["scenario"], label=c["label"], max_level=int(lv.max()),
                                    final_level=int(lv[-1]), alert=bool(len(hi)), t_alert=float(tt[hi[0]]) if len(hi) else np.nan,
                                    peak_R=float(R.max()), mean_R=float(R.mean()), dur=float(tt[-1])))
                if cfg == "iv" and c["scenario"] not in example:
                    example[c["scenario"]] = np.stack([tt, R, 100 * q, 100 * (rs if rs is not None else np.zeros_like(R)), 100 * rp])
        summ = {}
        for nm, rows in res.items():
            d = pd.DataFrame(rows)
            att, gen = d[d.label == "fake"], d[d.label == "real"]
            benign = d[(d.label == "real") & (d.scenario != "G2_enrolled_risky")]
            risky = d[d.scenario == "G2_enrolled_risky"]
            indom = d[d.scenario == "G4_hi_mr_genuine"]
            summ[nm] = {"attack_detection_pct": round(100 * att.alert.mean(), 2),
                        "false_alarm_pct": round(100 * gen.alert.mean(), 2),
                        "false_alarm_benign_genuine_pct": round(100 * benign.alert.mean(), 2),
                        "verification_prompt_genuine_risky_pct": round(100 * risky.alert.mean(), 2),
                        "false_alarm_in_domain_hi_mr_pct": round(100 * indom.alert.mean(), 2),
                        "attack_critical_pct": round(100 * (att.max_level == 3).mean(), 2),
                        "median_time_to_alert_s": round(float(att.t_alert.median()), 2),
                        "per_scenario": {s: {"n": int(len(x)), "alert_pct": round(100 * x.alert.mean(), 2),
                                             "critical_pct": round(100 * (x.max_level == 3).mean(), 2),
                                             "final_level_dist": {lv_: int((x.final_level == i).sum()) for i, lv_ in
                                                                  enumerate(["Low", "Moderate", "High", "Critical"])},
                                             "mean_peak_R": round(float(x.peak_R.mean()), 1),
                                             "median_t_alert": round(float(x.t_alert.median()), 2)}
                                         for s, x in d.groupby("scenario")}}
        e9["channels"][chan] = summ
        for s, arr in example.items():
            CURVES[f"call_{chan}_{s}"] = arr
        stamp(f"E9 {chan}: " + json.dumps({k: (v['attack_detection_pct'], v['false_alarm_pct']) for k, v in summ.items()}))
    OUT["E9_calls"] = e9

    # ---------------- E10: ASVspoof 2019 LA and In-the-Wild
    e10 = {}
    mla_tr, Fla_tr = load("la_train", [K])
    mla_ev, Fla_ev = load("la_eval", [K])
    mitw, Fitw = load("itw", [K])

    def utt_scores(m, F, head, t):
        # bona fide score = mean window log-odds of being genuine
        return m.assign(s=-head.logit(F[K]) / t).groupby("clip").agg(s=("s", "mean"), y=("y", "first"), gen=("gen", "first"))

    if mla_tr is not None and mla_ev is not None:
        Hla = Head("lr", wd(K)).fit(Fla_tr[K], mla_tr["y"].to_numpy())
        u = utt_scores(mla_ev, Fla_ev, Hla, 1.0)
        e10["LA_eval_trained_on_LA"] = {"EER": round(eer(1 - u.y, u.s)[0], 2), "min_tDCF": min_tdcf(u), "n_utts": int(len(u)),
                                        "per_attack_EER": {a: round(eer(1 - pd.concat([u[u.gen == "-"], g]).y,
                                                                         pd.concat([u[u.gen == "-"], g]).s)[0], 2)
                                                           for a, g in u[u.gen != "-"].groupby("gen")}}
        u0 = utt_scores(mla_ev, Fla_ev, H, tau)
        e10["LA_eval_trained_on_ours"] = {"EER": round(eer(1 - u0.y, u0.s)[0], 2), "min_tDCF": min_tdcf(u0)}
        if mitw is not None:
            ui = utt_scores(mitw, Fitw, Hla, 1.0)
            e10["ITW_trained_on_LA"] = {"EER": round(eer(1 - ui.y, ui.s)[0], 2), "n_utts": int(len(ui))}
            ui0 = utt_scores(mitw, Fitw, H, tau)
            e10["ITW_trained_on_ours"] = {"EER": round(eer(1 - ui0.y, ui0.s)[0], 2)}
            Hc = Head("lr", wd(K)).fit(np.r_[Ftr[K], Fla_tr[K]], np.r_[ytr, mla_tr["y"].to_numpy()])
            uic = utt_scores(mitw, Fitw, Hc, 1.0)
            e10["ITW_trained_on_ours_plus_LA"] = {"EER": round(eer(1 - uic.y, uic.s)[0], 2)}
    OUT["E10_benchmarks"] = e10
    stamp("E10 " + json.dumps({k: v.get("EER") for k, v in e10.items()}))

    json.dump(OUT, open(RES / "results.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    np.savez_compressed(RES / "curves.npz", **CURVES)
    stamp("stage 4 experiments finished; latency benchmark")
    import subprocess
    import sys
    layer = K.split("_L")[1]
    for dev in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        subprocess.run([sys.executable, "latency.py", K.split("_L")[0], layer, dev, "100"], check=False)
    stamp("stage 4 finished")


def min_tdcf(u):
    """ASVspoof 2019 legacy min t-DCF (Kinnunen et al.) using the official LA eval ASV scores."""
    f = [p for p in RES.glob("*asv*eval*scores*.txt")] + [p for p in RES.glob("ASVspoof2019.LA.asv.eval*.txt")]
    if not f:
        return None
    a = pd.read_csv(f[0], sep=r"\s+", header=None)
    key, sc = a.iloc[:, -2].astype(str), a.iloc[:, -1].astype(float)
    tar, non, spf = sc[key == "target"].to_numpy(), sc[key == "nontarget"].to_numpy(), sc[key == "spoof"].to_numpy()
    _, thr = eer(np.r_[np.ones(len(tar)), np.zeros(len(non))], np.r_[tar, non])
    Pfa_asv, Pmiss_asv = (non >= thr).mean(), (tar < thr).mean()
    Pmiss_spoof_asv = (spf < thr).mean()
    Pspoof, Cmiss_asv, Cfa_asv, Cmiss_cm, Cfa_cm = 0.05, 1, 10, 1, 10
    Ptar, Pnon = (1 - Pspoof) * 0.99, (1 - Pspoof) * 0.01
    C1 = Ptar * (Cmiss_cm - Cmiss_asv * Pmiss_asv) - Pnon * Cfa_asv * Pfa_asv
    C2 = Cfa_cm * Pspoof * (1 - Pmiss_spoof_asv)
    bona, spoof = u[u.y == 0].s.to_numpy(), u[u.y == 1].s.to_numpy()
    ts = np.sort(np.r_[bona, spoof, -np.inf, np.inf])
    Pmiss_cm = np.searchsorted(np.sort(bona), ts, side="left") / len(bona)
    Pfa_cm = 1 - np.searchsorted(np.sort(spoof), ts, side="left") / len(spoof)
    t = C1 * Pmiss_cm + C2 * Pfa_cm
    return round(float(t.min() / min(C1, C2)), 4)


if __name__ == "__main__":
    main()
