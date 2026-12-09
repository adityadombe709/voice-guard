"""Zero-shot voice cloning with XTTS-v2 (run with .venv-xtts).

Usage: python research/src/generate_xtts.py <manifest.csv> [...]
Every row with gen == 'xtts' and a missing output is synthesised, cloning the
speaker of row['ref'] (a few seconds of genuine speech, as in the threat model).
"""
import csv
import os
import sys
import time
from pathlib import Path

os.environ["COQUI_TOS_AGREED"] = "1"
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from TTS.api import TTS  # noqa: E402

DATA = Path(os.environ.get("VS_DATA", Path(__file__).resolve().parents[2] / "data"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(1234)
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(DEV)
for man in sys.argv[1:]:
    rows = [r for r in csv.DictReader(open(man, encoding="utf8"))
            if r["gen"] == "xtts" and not (DATA / r["path"]).exists()]
    t0 = time.time()
    for i, r in enumerate(rows):
        out = DATA / r["path"]
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            wav = tts.tts(text=r["text"], speaker_wav=str(DATA / r["ref"]), language=r["lang"])
            import librosa
            y = librosa.resample(np.asarray(wav, dtype=np.float32), orig_sr=24000, target_sr=16000)
            sf.write(out, y, 16000, subtype="PCM_16")
        except Exception as e:
            print("fail", r["id"], e, flush=True)
        if i % 20 == 0:
            print(f"{man} {i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    print("done", man, len(rows), flush=True)
