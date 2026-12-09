"""Feature extraction (pipeline modules 2-4) for every evaluation set.

For each (clip, condition) the raw audio is degraded by the channel condition,
pre-processed (loudness norm, denoise, VAD trim), cut into windows and turned into
  * hand  : MFCC/log-Mel/spectral statistics (baseline features)
  * pros  : prosodic vector (F0 mean/std/range, voicing, energy std, rate)
  * w2v2  : mean+std pooled hidden states of wav2vec2-base     (per layer)
  * xlsr  : mean+std pooled hidden states of XLS-R 300M          (per layer)
  * ecapa : ECAPA-TDNN speaker embedding                          (optional)
CPU work runs in DataLoader workers, the encoders on the GPU.
"""
from __future__ import annotations

import csv
import json
import os
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from common import (CODECS, DATA, DL, FEAT, IN_ROOTS, SR, add_noise, codec, colored_noise, load, preprocess, reverb,
                    windows)

BACKBONES = {"w2v2": "facebook/wav2vec2-base", "xlsr": "facebook/wav2vec2-xls-r-300m"}
_ffmpeg_encoders = None


def available_codecs():
    global _ffmpeg_encoders
    import subprocess
    if _ffmpeg_encoders is None:
        _ffmpeg_encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    out = [c for c in CODECS if CODECS[c][0][3] in _ffmpeg_encoders]
    return out


# ------------------------------------------------------------------ noise pools
_esc, _babble = None, None


def esc50_pool():
    """ESC-50 environmental noise (used only at test time -> unseen noise types)."""
    global _esc
    if _esc is None:
        d = DL / "ESC-50-master" / "audio"
        files = sorted(d.glob("*.wav"))
        _esc = files
    return _esc


def babble(rng, n):
    global _babble
    if _babble is None:
        _babble = sorted(f for r in [DATA, *IN_ROOTS] for sub in ("train", "val") for f in (r / "real" / sub).glob("*.wav"))
        _babble = [f for f in _babble if "/train/" in str(f)] or _babble
    out = np.zeros(n, np.float32)
    for f in rng.choice(_babble, 3, replace=False):
        y = load(f)
        y = np.tile(y, int(np.ceil(n / len(y))))[:n]
        out += y / (np.std(y) + 1e-9)
    return out


def apply_condition(y, cond: dict, rng):
    t = cond["type"]
    if t == "clean":
        return y
    if t == "chain":
        for st in cond["steps"]:
            y = apply_condition(y, st, rng)
        return y
    if t == "noise":
        if cond["src"] == "esc50":
            n = load(rng.choice(esc50_pool()))
        else:
            kind = rng.choice(["white", "pink", "brown", "babble"])
            n = babble(rng, len(y)) if kind == "babble" else colored_noise(len(y), kind, rng)
        return add_noise(y, n, cond["snr"], rng)
    if t == "reverb":
        return reverb(y, rng)
    if t == "codec":
        return codec(y, cond["name"], loss=cond.get("loss", 0.0), rng=rng)
    if t == "aug":  # random training augmentation (train noise types only)
        cs = available_codecs()
        choice = rng.choice(["noise", "reverb", "codec", "codec_noise"])
        if choice == "noise":
            return apply_condition(y, {"type": "noise", "src": "train", "snr": rng.uniform(5, 20)}, rng)
        if choice == "reverb":
            return reverb(y, rng)
        name = rng.choice(cs)
        y = codec(y, name, loss=rng.choice([0, 0, 0.03]), rng=rng)
        if choice == "codec_noise":
            y = apply_condition(y, {"type": "noise", "src": "train", "snr": rng.uniform(10, 25)}, rng)
        return y
    raise ValueError(cond)


# ------------------------------------------------------------- per-window feats
def hand_feats(w):
    import librosa
    out = []
    for x in w:
        S = np.abs(librosa.stft(x, n_fft=512, hop_length=160)) ** 2
        mel = librosa.power_to_db(librosa.feature.melspectrogram(S=S, sr=SR, n_mels=40))
        mf = librosa.feature.mfcc(S=mel, n_mfcc=20)
        d = librosa.feature.delta(mf)
        sp = np.vstack([librosa.feature.spectral_centroid(S=np.sqrt(S), sr=SR),
                        librosa.feature.spectral_bandwidth(S=np.sqrt(S), sr=SR),
                        librosa.feature.spectral_rolloff(S=np.sqrt(S), sr=SR),
                        librosa.feature.spectral_flatness(S=np.sqrt(S)),
                        librosa.feature.zero_crossing_rate(x, frame_length=512, hop_length=160)[:, :S.shape[1]]])
        m = np.vstack([mf, d, mel, sp])
        out.append(np.concatenate([m.mean(1), m.std(1)]))
    return np.asarray(out, np.float32)


def prosody_feats(w):
    import parselmouth
    out = []
    for x in w:
        snd = parselmouth.Sound(x.astype(np.float64), SR)
        f0 = snd.to_pitch(time_step=0.01, pitch_floor=60, pitch_ceiling=500).selected_array["frequency"]
        v = f0[f0 > 0]
        st = 12 * np.log2(v / 100) if len(v) > 2 else np.zeros(3)
        inten = snd.to_intensity(minimum_pitch=60).values[0]
        inten = inten[np.isfinite(inten)]
        # syllable-rate proxy: intensity peaks above median per second
        pk = 0
        if len(inten) > 3:
            thr = np.median(inten)
            pk = int(np.sum((inten[1:-1] > inten[:-2]) & (inten[1:-1] > inten[2:]) & (inten[1:-1] > thr)))
        out.append([st.mean(), st.std(), np.ptp(st), len(v) / max(1, len(f0)),
                    inten.std() if len(inten) else 0, pk / (len(x) / SR)])
    return np.nan_to_num(np.asarray(out, np.float32))


# --------------------------------------------------------------------- dataset
def pick_windows(y, policy, win, rng):
    if policy == "rand4":
        w = windows(y, win=win, hop=0.25)
        idx = np.sort(rng.choice(len(w), min(4, len(w)), replace=False))
        return w[idx], idx * 0.25
    if policy == "hop1max8":
        w = windows(y, win=win, hop=1.0)[:8]
        return w, np.arange(len(w)) * 1.0
    if policy == "first":  # utterance benchmarks: up to 4 windows, hop 1 s
        w = windows(y, win=win, hop=1.0)[:4]
        return w, np.arange(len(w)) * 1.0
    if policy == "stream":
        w = windows(y, win=win, hop=0.5)
        return w, np.arange(len(w)) * 0.5
    raise ValueError(policy)


class Items(torch.utils.data.Dataset):
    """items: list of dicts with path (abs), cond (dict), policy, win, key."""

    def __init__(self, items, do_denoise=True, want_hand=True, want_pros=True):
        self.items, self.dn, self.wh, self.wp = items, do_denoise, want_hand, want_pros

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        rng = np.random.default_rng(zlib.crc32(it["key"].encode()))
        try:
            if it.get("paths"):
                gap = np.zeros(int(0.4 * SR), np.float32)
                y = np.concatenate([np.concatenate([load(p), gap]) for p in it["paths"]])
            else:
                y = load(it["path"])
            if it.get("max_sec"):
                y = y[: int(it["max_sec"] * SR)]
            y = apply_condition(y, it["cond"], rng)
            y = preprocess(y, do_denoise=self.dn)
            w, t = pick_windows(y, it["policy"], it.get("win", 2.0), rng)
            h = hand_feats(w) if self.wh else np.zeros((len(w), 0), np.float32)
            p = prosody_feats(w) if self.wp else np.zeros((len(w), 0), np.float32)
            return dict(i=i, w=w.astype(np.float32), t=t, hand=h, pros=p, ok=True)
        except Exception as e:  # corrupt file etc.
            print("item failed", it["key"], repr(e)[:200], flush=True)
            return dict(i=i, ok=False)


class Encoders:
    def __init__(self, names, layers=None, ecapa=False, device=None):
        from transformers import AutoFeatureExtractor, AutoModel
        self.dev = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.models, self.norm, self.layers = {}, {}, layers or {}
        for n in names:
            m = AutoModel.from_pretrained(BACKBONES[n]).to(self.dev).eval()
            if self.dev == "cuda":
                m = m.half()
            self.models[n] = m
            self.norm[n] = AutoFeatureExtractor.from_pretrained(BACKBONES[n]).do_normalize
        self.ecapa = None
        if ecapa:
            from speechbrain.inference.speaker import EncoderClassifier
            self.ecapa = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb",
                                                        savedir=str(FEAT.parent / "models" / "ecapa"),
                                                        run_opts={"device": self.dev})

    @torch.no_grad()
    def __call__(self, w):
        x = torch.from_numpy(w).to(self.dev)
        out = {}
        for n, m in self.models.items():
            xi = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-7) if self.norm[n] else x
            hs = m(xi.half() if self.dev == "cuda" else xi, output_hidden_states=True).hidden_states
            sel = self.layers.get(n) or range(len(hs))
            for l in sel:
                h = hs[l].float()
                out[f"{n}_L{l}"] = torch.cat([h.mean(1), h.std(1)], 1).cpu().numpy().astype(np.float16)
        if self.ecapa is not None:
            e = self.ecapa.encode_batch(x.float()).squeeze(1)
            out["ecapa"] = torch.nn.functional.normalize(e, dim=1).cpu().numpy().astype(np.float32)
        return out


def _first(b):
    return b[0]


def run(name, items, enc: Encoders | None, batch_windows=64, workers=None, do_denoise=True,
        want_hand=True, want_pros=True, meta_cols=(), root=None):
    """Extract features for `items` into <root or FEAT>/name. Skips if already complete."""
    out = Path(root or FEAT) / name
    if (out / "done.json").exists():
        print("skip", name)
        return out
    if not items:
        print("empty set, skipped:", name, flush=True)
        return out
    out.mkdir(parents=True, exist_ok=True)
    workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 1)
    dl = torch.utils.data.DataLoader(Items(items, do_denoise, want_hand, want_pros), batch_size=1,
                                     num_workers=workers, collate_fn=_first, prefetch_factor=8 if workers else None,
                                     persistent_workers=False)
    meta, bufs, pend, t0 = [], {}, [], time.time()

    def flush():
        if not pend:
            return
        W = np.concatenate([p["w"] for p in pend])
        feats = enc(W) if enc else {}
        feats["hand"] = np.concatenate([p["hand"] for p in pend])
        feats["pros"] = np.concatenate([p["pros"] for p in pend])
        for k, v in feats.items():
            bufs.setdefault(k, []).append(v)
        pend.clear()

    for n, r in enumerate(dl):
        if not r["ok"]:
            continue
        it = items[r["i"]]
        for j, t in enumerate(r["t"]):
            meta.append({"key": it["key"], "clip": it["clip"], "win_idx": j, "t": float(t),
                         **{c: it.get(c, "") for c in meta_cols}})
        pend.append(r)
        if sum(len(p["w"]) for p in pend) >= batch_windows:
            flush()
        if n % 500 == 0:
            print(f"{name}: {n}/{len(items)} items, {len(meta)} windows, {time.time() - t0:.0f}s", flush=True)
    flush()
    for k, v in bufs.items():
        np.save(out / f"{k}.npy", np.concatenate(v))
    with open(out / "meta.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    json.dump({"items": len(items), "windows": len(meta), "sec": time.time() - t0}, open(out / "done.json", "w"))
    print(f"{name}: done {len(meta)} windows in {time.time() - t0:.0f}s", flush=True)
    return out


def load_set(name, keys, root=None):
    import pandas as pd
    d = Path(root or FEAT) / name
    meta = pd.read_csv(d / "meta.csv", keep_default_na=False)
    return meta, {k: np.load(d / f"{k}.npy").astype(np.float32) for k in keys}
