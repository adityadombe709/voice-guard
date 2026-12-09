"""Stage 2 (Kaggle GPU): feature extraction for all evaluation sets + layer search.

Phase A  train (clean + augmented) and val, ALL encoder layers -> layer/backbone search on val EER
Phase B  every test condition, window lengths, LibriSpeech speaker trials and simulated calls,
         using only the selected layer of each backbone.
Outputs (FEAT): one folder per set with meta.csv + <feature>.npy, and layer_search.json.
"""
import csv
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

import extract as X
from common import DL, FEAT, RES, SEED, load, preprocess, resolve

SMOKE = os.environ.get("VS_SMOKE") == "1"
TMP = Path(os.environ.get("VS_TMP", "/tmp/featA"))
META = ("label", "gen", "lang", "split", "speaker", "voice", "cond_name", "win", "call", "scenario")


def manifest(rel):
    p = resolve(rel)
    return list(csv.DictReader(open(p, encoding="utf8"))) if p.exists() else []


def clips(split):
    real = {"train": "train", "val": "dev", "test": "test"}.get(split, split)
    rows = manifest(f"real/manifest_{real}.csv") + manifest(f"fake/manifest_{split}.csv")
    rows = [r for r in rows if resolve(r["path"]).exists()]
    if SMOKE and not rows and split == "train":
        rows = clips("val")
    if SMOKE:
        rng = np.random.default_rng(0)
        rows = [rows[i] for i in rng.permutation(len(rows))[:12]]
    return rows


def items(rows, cond_name, cond, policy, win=2.0, **extra):
    return [dict(path=str(resolve(r["path"])), clip=r["id"], key=f"{r['id']}|{cond_name}|{policy}|{win}",
                 cond=cond, policy=policy, win=win, label=r["label"], gen=r["gen"], lang=r["lang"],
                 split=r["split"], speaker=r.get("speaker", ""), voice=r.get("voice", ""), cond_name=cond_name,
                 **extra) for r in rows]


def fix_meta(its):
    return its


# ------------------------------------------------------------- layer search
def eer(y, s):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2 * 100)


def torch_lr(Xtr, ytr, Xva, wd, epochs=300):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = torch.tensor((Xtr - mu) / sd, device=dev)
    B = torch.tensor((Xva - mu) / sd, device=dev)
    y = torch.tensor(ytr, device=dev, dtype=torch.float32)
    lin = torch.nn.Linear(A.shape[1], 1).to(dev)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=wd)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(A).squeeze(1), y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return lin(B).squeeze(1).cpu().numpy()


def layer_search(tr, va):
    mtr, mva = (X.load_set(n, [], root=TMP)[0] for n in (tr, va))
    ytr, yva = (m["label"].eq("fake").to_numpy(np.float32) for m in (mtr, mva))
    res = []
    for f in sorted(Path(TMP / tr).glob("*.npy")):
        k = f.stem
        if k == "pros":
            continue
        A = np.load(f).astype(np.float32)
        Bv = np.load(TMP / va / f.name).astype(np.float32)
        for wd in (1e-4, 1e-3, 1e-2):
            res.append({"feat": k, "wd": wd, "val_eer": eer(yva, torch_lr(A, ytr, Bv, wd))})
        print("layer search", k, min(r["val_eer"] for r in res if r["feat"] == k), flush=True)
    best = {}
    for b in ("hand", "w2v2", "xlsr"):
        rr = [r for r in res if r["feat"] == b or r["feat"].startswith(b + "_L")]
        if rr:
            best[b] = min(rr, key=lambda r: r["val_eer"])
    prop = min(("w2v2", "xlsr"), key=lambda b: best[b]["val_eer"] if b in best else 1e9)
    out = {"all": res, "best": best, "proposed": prop}
    json.dump(out, open(RES / "layer_search.json", "w"), indent=1)
    print("BEST", json.dumps(best), "proposed:", prop, flush=True)
    return out


def keep_best(name, best):
    """Copy a phase-A set into FEAT keeping only the selected layers."""
    src, dst = TMP / name, FEAT / name
    dst.mkdir(parents=True, exist_ok=True)
    keep = {"meta.csv", "done.json", "hand.npy", "pros.npy"} | {best[b]["feat"] + ".npy" for b in best if b != "hand"}
    for f in src.iterdir():
        if f.name in keep:
            shutil.copy(f, dst / f.name)


# ----------------------------------------------------------- calls (risk engine)
def build_calls():
    """Simulated calls. Returns list of dicts(call, scenario, paths, context...)."""
    rng = np.random.default_rng(SEED)
    lib = manifest("real/manifest_libri.csv")
    clones = [r for r in manifest("fake/manifest_libri.csv") if resolve(r["path"]).exists()]
    by = {}
    for r in lib:
        by.setdefault(r["speaker"], []).append(r)
    cl = {}
    for r in clones:
        cl.setdefault(r["speaker"], []).append(r)
    calls = []

    def add(sc, paths, known, req, urg, claimed, lang="en", label="real"):
        calls.append(dict(call=f"{sc}_{len(calls):04d}", scenario=sc, paths=[str(resolve(p)) for p in paths],
                          known=int(known), request=req, urgency=urg, claimed=claimed, lang=lang, label=label))

    spks = sorted(by)[: 4 if SMOKE else None]
    for spk in spks:
        pool = [r["path"] for r in by[spk][9:]]
        pick = lambda: list(rng.choice(pool, 3, replace=False))  # noqa: E731
        for _ in range(2):
            add("G1_enrolled_benign", pick(), True, "info", "low", spk)
        for _ in range(2):
            add("G2_enrolled_risky", pick(), True, "money", "high", spk)
        add("G3_unknown_genuine", pick(), False, "info", "low", "")
        c = sorted((r["path"] for r in cl.get(spk, [])))
        if len(c) >= 6:
            add("A1_clone_risky", c[0:3], True, "money", "high", spk, label="fake")
            add("A1_clone_risky", c[3:6], True, "otp", "high", spk, label="fake")
            add("A2_clone_benign", [c[0], c[2], c[4]], True, "info", "low", spk, label="fake")
    test = manifest("real/manifest_test.csv") + manifest("fake/manifest_test.csv")
    test = [r for r in test if resolve(r["path"]).exists()]
    edge = {}
    for r in test:
        if r["gen"] == "edge" and r["lang"] == "en":
            edge.setdefault(r["voice"], []).append(r["path"])
    n = 0
    for v, ps in sorted(edge.items()):
        for i in range(0, len(ps) - 2, 3):
            if n < (2 if SMOKE else 40):
                add("A3_tts_unknown", ps[i:i + 3], False, "otp", "high", "", label="fake")
                n += 1
    for lang in ("hi", "mr"):
        rr = [r for r in test if r["lang"] == lang and r["label"] == "real"]
        ff = [r for r in test if r["lang"] == lang and r["label"] == "fake" and r["gen"] != "gtts"]
        k = 2 if SMOKE else 50
        for r in [rr[i] for i in rng.permutation(len(rr))[:k]]:
            add("G4_hi_mr_genuine", [r["path"]], False, "info", "low", "", lang=lang)
        for r in [ff[i] for i in rng.permutation(len(ff))[:k]]:
            add("A4_hi_mr_synthetic", [r["path"]], False, "money", "high", "", lang=lang, label="fake")
    with open(RES / "calls.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=["call", "scenario", "lang", "label", "known", "request", "urgency", "claimed", "n_utt"])
        w.writeheader()
        for c in calls:
            w.writerow({k: c[k] for k in w.fieldnames if k != "n_utt"} | {"n_utt": len(c["paths"])})
    print("calls", {s: sum(c["scenario"] == s for c in calls) for s in sorted({c["scenario"] for c in calls})})
    return calls


# ------------------------------------------------------ utterance-level ECAPA
def utt_ecapa(name, rows, enc):
    out = FEAT / name
    if not rows or (out / "done.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    E, meta = [], []
    for r in rows:
        y = preprocess(load(resolve(r["path"])))
        with torch.no_grad():
            e = enc.ecapa.encode_batch(torch.from_numpy(y)[None].to(enc.dev)).squeeze()
        E.append(torch.nn.functional.normalize(e, dim=0).cpu().numpy())
        meta.append({k: r.get(k, "") for k in ("id", "label", "gen", "speaker", "path", "split")})
    np.save(out / "ecapa.npy", np.asarray(E, np.float32))
    with open(out / "meta.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    json.dump({"n": len(meta)}, open(out / "done.json", "w"))
    print(name, len(meta), flush=True)


def main():
    t0 = time.time()
    if not SMOKE and not (DL / "ESC-50-master").exists():
        subprocess.run(f"mkdir -p {DL} && cd {DL} && curl -sSL -o esc.zip https://github.com/karoldvl/ESC-50/archive/master.zip"
                       f" && unzip -q esc.zip && rm esc.zip", shell=True, check=True)
    codecs = X.available_codecs()
    print("codecs available:", codecs, flush=True)
    tr, va, te = clips("train"), clips("val"), clips("test")
    print("clips train/val/test", len(tr), len(va), len(te), flush=True)

    part = os.environ.get("VS_PART", "AB")  # A: layer search only; B: everything after it
    if "A" in part:
        # ---------------- phase A: all layers
        encA = X.Encoders(["w2v2", "xlsr"])
        trainA = items(tr, "clean", {"type": "clean"}, "rand4") + items(tr, "aug", {"type": "aug"}, "rand4")
        X.run("trainA", fix_meta(trainA), encA, meta_cols=META, root=TMP)
        X.run("valA", fix_meta(items(va, "clean", {"type": "clean"}, "hop1max8")), encA, meta_cols=META, root=TMP)
        ls = layer_search("trainA", "valA")
        for n in ("trainA", "valA"):
            keep_best(n, ls["best"])
        del encA
        torch.cuda.empty_cache()
        print(f"phase A done {(time.time() - t0) / 60:.1f} min", flush=True)
        if "B" not in part:
            return
    else:
        import glob
        hits = glob.glob("/kaggle/input/**/layer_search.json", recursive=True) + [str(RES / "layer_search.json")]
        ls = json.load(open(next(h for h in hits if os.path.exists(h))))
        print("layer search from stage 2a:", ls["best"], flush=True)
    best = ls["best"]

    # ---------------- phase B: selected layers only
    layers = {b: [int(best[b]["feat"].split("_L")[1])] for b in ("w2v2", "xlsr")}
    encB = X.Encoders(["w2v2", "xlsr"], layers=layers, ecapa=True)
    X.run("test_clean", fix_meta(items(te, "clean", {"type": "clean"}, "hop1max8")), encB, meta_cols=META)

    # stratified subset for degraded conditions
    rng = np.random.default_rng(SEED)
    S = []
    for lang in ("en", "hi", "mr"):
        for lab, gens, k in (("real", None, 120), ("fake", ("edge", "mms", "xtts"), 120), ("fake", ("gtts",), 40)):
            rr = [r for r in te if r["lang"] == lang and r["label"] == lab and (gens is None or r["gen"] in gens)]
            S += [rr[i] for i in rng.permutation(len(rr))[: (3 if SMOKE else k)]]
    conds = {f"noise{snr}": {"type": "noise", "src": "esc50" if not SMOKE else "train", "snr": snr} for snr in (20, 10, 5)}
    conds["reverb"] = {"type": "reverb"}
    for c in codecs:
        conds[c] = {"type": "codec", "name": c}
    if "opus" in codecs:
        conds["opus_loss5"] = {"type": "codec", "name": "opus", "loss": 0.05}
    if "g711" in codecs:
        conds["g711_noise10"] = {"type": "codec", "name": "g711"}  # codec then additive noise below
    for cn, c in conds.items():
        its = items(S, cn, c, "hop1max8")
        if cn == "g711_noise10":
            for it in its:
                it["cond"] = {"type": "chain", "steps": [{"type": "codec", "name": "g711"},
                                                         {"type": "noise", "src": "esc50" if not SMOKE else "train", "snr": 10}]}
        X.run(f"test_{cn}", fix_meta(its), encB, meta_cols=META)

    # LibriSpeech windows (detector scores for speaker-trial fusion)
    lib = [r for r in manifest("real/manifest_libri.csv") + manifest("fake/manifest_libri.csv") if resolve(r["path"]).exists()]
    if SMOKE:
        lib = lib[:10] + [r for r in lib if r["label"] == "fake"][:4]
    X.run("libri_win", fix_meta(items(lib, "clean", {"type": "clean"}, "hop1max8")), encB, meta_cols=META)
    dev = manifest("real/manifest_libridev.csv")[: 20 if SMOKE else None]
    X.run("libridev_win", fix_meta(items(dev, "clean", {"type": "clean"}, "hop1max8")), encB, meta_cols=META,
          want_hand=False)
    utt_ecapa("libri_utt", lib, encB)
    utt_ecapa("libridev_utt", dev, encB)

    # streaming validation clips (EMA lambda and prosody scale calibration)
    X.run("val_stream", fix_meta(items(va, "clean", {"type": "clean"}, "stream")), encB, meta_cols=META, want_hand=False)

    # simulated calls, clean channel and G.711 telephone channel
    calls = build_calls()
    for chan, cond in (("clean", {"type": "clean"}), ("g711", {"type": "codec", "name": "g711"})):
        if chan == "g711" and "g711" not in codecs:
            continue
        its = [dict(paths=c["paths"], clip=c["call"], key=f"{c['call']}|{chan}", cond=cond, policy="stream", win=2.0,
                    call=c["call"], scenario=c["scenario"], label=c["label"], lang=c["lang"], cond_name=chan)
               for c in calls]
        X.run(f"calls_{chan}", fix_meta(its), encB, meta_cols=META, want_hand=False)
    del encB
    torch.cuda.empty_cache()

    # window-length trade-off (proposed backbone only)
    prop = ls["proposed"]
    encL = X.Encoders([prop], layers={prop: layers[prop]})
    half = [tr[i] for i in np.random.default_rng(SEED).permutation(len(tr))[: len(tr) // 2]]
    for L in (1.0, 3.0, 4.0):
        tag = f"L{int(L)}"
        X.run(f"trainA_{tag}", fix_meta(items(half, "clean", {"type": "clean"}, "rand4", win=L)
                                         + items(half, "aug", {"type": "aug"}, "rand4", win=L)), encL, meta_cols=META,
              want_hand=False, want_pros=False)
        X.run(f"valA_{tag}", fix_meta(items(va, "clean", {"type": "clean"}, "hop1max8", win=L)), encL, meta_cols=META,
              want_hand=False, want_pros=False)
        X.run(f"test_clean_{tag}", fix_meta(items(S, "clean", {"type": "clean"}, "hop1max8", win=L)), encL,
              meta_cols=META, want_hand=False, want_pros=False)
    X.run("trainA_L2half", fix_meta(items(half, "clean", {"type": "clean"}, "rand4")
                                    + items(half, "aug", {"type": "aug"}, "rand4")), encL, meta_cols=META,
          want_hand=False, want_pros=False)
    for f in ("dataset_stats.json",):
        p = resolve(f"../results/{f}")
        if p.exists():
            shutil.copy(p, RES / f)
    print(f"stage 2 finished in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
