"""Per-window processing latency of the streaming pipeline (Section V, latency / RTF).

For each analysed window: pre-processing (loudness, denoise, VAD), prosody, SSL encoder truncated at the
selected layer, linear head + calibration + EMA, ECAPA embedding + cosine, risk fusion.
Usage: python research/src/latency.py <backbone> <layer> <device> [n_windows]   -> RES/latency_<device>_<host>.json
"""
import json
import platform
import sys
import time

import numpy as np
import torch

import extract as X
from common import DATA, IN_ROOTS, RES, SR, load, preprocess


def timeit(fn, sync):
    t = time.perf_counter()
    out = fn()
    sync()
    return out, (time.perf_counter() - t) * 1000


def main(backbone, layer, device, n=100):
    from speechbrain.inference.speaker import EncoderClassifier
    from transformers import AutoModel

    torch.set_num_threads(max(1, torch.get_num_threads()))
    sync = (lambda: torch.cuda.synchronize()) if device == "cuda" else (lambda: torch.mps.synchronize()) if device == "mps" else (lambda: None)
    m = AutoModel.from_pretrained(X.BACKBONES[backbone]).eval()
    m.encoder.layers = m.encoder.layers[:max(1, layer)]  # only the layers up to the selected one are needed
    m = m.to(device)
    if device == "cuda":
        m = m.half()
    ecapa = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": device})
    w = torch.randn(1, 2 * m.config.hidden_size, device=device)
    ref = torch.nn.functional.normalize(torch.randn(192, device=device), dim=0)
    rng = np.random.default_rng(0)
    wavs = [f for r in [DATA, *IN_ROOTS] for f in sorted((r / "real").glob("*/*.wav"))]
    speech = np.concatenate([load(f) for f in wavs[:3]]) if wavs else rng.standard_normal(SR * 6).astype(np.float32) * 0.1
    out = {"device": device, "host": platform.processor() or platform.machine(), "torch": torch.__version__,
           "backbone": backbone, "layer": layer, "n": n, "windows": {}}
    if device == "cuda":
        out["gpu"] = torch.cuda.get_device_name(0)
    for L in (1.0, 2.0, 3.0, 4.0):
        x = speech[: int(L * SR)]
        T = {k: [] for k in ("preprocess", "prosody", "encoder", "head", "ecapa", "fusion", "total")}
        for i in range(n + 10):
            t0 = time.perf_counter()
            y, a = timeit(lambda: preprocess(x), sync)
            y = np.pad(y, (0, max(0, int(L * SR) - len(y))))
            _, b = timeit(lambda: X.prosody_feats(y[None]), sync)

            def enc():
                with torch.no_grad():
                    t = torch.from_numpy(y)[None].to(device)
                    t = (t - t.mean()) / (t.std() + 1e-7)
                    hs = m(t.half() if device == "cuda" else t, output_hidden_states=True).hidden_states[-1].float()
                    return torch.cat([hs.mean(1), hs.std(1)], 1)
            h, c = timeit(enc, sync)
            _, d = timeit(lambda: torch.sigmoid((h * w).sum() / 1.3).item(), sync)

            def spk():
                with torch.no_grad():
                    e = ecapa.encode_batch(torch.from_numpy(y)[None].to(device)).squeeze()
                    return float(torch.nn.functional.normalize(e, dim=0) @ ref)
            _, e = timeit(spk, sync)
            _, f = timeit(lambda: 100 * (0.45 * 0.5 + 0.30 * 0.1 + 0.10 * 0.2 + 0.15 * 0.6), sync)
            tot = (time.perf_counter() - t0) * 1000
            if i >= 10:
                for k, v in zip(T, (a, b, c, d, e, f, tot)):
                    T[k].append(v)
        r = {k: {"mean": round(float(np.mean(v)), 2), "p50": round(float(np.median(v)), 2),
                 "p95": round(float(np.percentile(v, 95)), 2)} for k, v in T.items()}
        r["rtf_per_hop_0.5s"] = round(r["total"]["mean"] / 500, 3)
        r["time_to_first_score_ms"] = round(L * 1000 + r["total"]["mean"], 1)
        out["windows"][f"{int(L)}s"] = r
        print(device, f"L={L}", json.dumps({k: r[k]["mean"] for k in T}), "RTF", r["rtf_per_hop_0.5s"], flush=True)
    import os
    tag = "kaggle" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.path.exists("/kaggle") else "local"
    json.dump(out, open(RES / f"latency_{device}_{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 100)
