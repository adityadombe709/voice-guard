"""Quick Kaggle environment test: one MMS clip, one XTTS clone, encoders load on GPU."""
import os
import subprocess
import sys
import time

import numpy as np
import torch

from common import DATA, save

t = time.time()
from transformers import AutoTokenizer, VitsModel  # noqa: E402
tok = AutoTokenizer.from_pretrained("facebook/mms-tts-hin")
m = VitsModel.from_pretrained("facebook/mms-tts-hin")
with torch.no_grad():
    y = m(**tok("नमस्ते, यह एक परीक्षण है।", return_tensors="pt")).waveform[0].numpy()
ref = DATA / "ref.wav"
save(ref, np.asarray(y), m.config.sampling_rate)
print("MMS ok", len(y) / m.config.sampling_rate, "s", flush=True)
import extract as X  # noqa: E402
enc = X.Encoders(["w2v2", "xlsr"], ecapa=True)
print("encoders ok on", enc.dev, {k: v.shape for k, v in enc(np.random.randn(4, 32000).astype(np.float32)).items() if "L5" in k or k == "ecapa"}, flush=True)
code = f'''
import os, torch; os.environ["COQUI_TOS_AGREED"]="1"
from TTS.api import TTS
t=TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda" if torch.cuda.is_available() else "cpu")
import time; s=time.time()
w=t.tts(text="This is a short cloning test sentence for the experiment.", speaker_wav="{ref}", language="en")
print("XTTS ok", len(w)/24000, "s audio in", round(time.time()-s,1), "s", flush=True)
'''
subprocess.run([os.environ.get("VS_XTTS_PY", sys.executable), "-c", code], check=True)
print("codecs", X.available_codecs())
print(f"envtest finished in {time.time() - t:.0f}s")
