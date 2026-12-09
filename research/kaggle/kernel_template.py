# Auto-generated Kaggle kernel: runs one stage of the VoiceShield experiments.
import glob
import os
import shutil
import subprocess
import sys
import tarfile
import time

STAGE, _, PART = "__STAGE__".partition(":")
NEEDS_XTTS = __XTTS__
T0 = time.time()
W = "/kaggle/working"


def sh(cmd, **kw):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, **kw)


def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


# ---- code: from the private dataset <user>/vs-code
sh("find /kaggle/input -maxdepth 5 | head -20")
hits = [h for h in glob.glob("/kaggle/input/**/common.py", recursive=True) if "vs-code" in h]
src = os.path.dirname(hits[0])
shutil.copytree(src, "/tmp/src", dirs_exist_ok=True)
log(f"code from {src}")
sh("curl -sS -o /dev/null -w 'internet check: HTTP %{http_code}\\n' https://huggingface.co || "
   "(echo 'NO INTERNET: enable phone verification / internet for this kernel'; exit 1)")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv || true")

# ---- dependencies
hub = subprocess.run([sys.executable, "-c", "import huggingface_hub as h; print(h.__version__)"], capture_output=True,
                     text=True).stdout.strip()
sh(f"{sys.executable} -m pip install -q speechbrain silero-vad noisereduce praat-parselmouth edge-tts gTTS soundfile "
   f"librosa scikit-learn 'huggingface_hub=={hub}' 2>&1 | tail -2")
sh(f"""{sys.executable} -c "
from transformers import VitsModel, AutoModel, AutoTokenizer
from speechbrain.inference.speaker import EncoderClassifier
import silero_vad, parselmouth, noisereduce, edge_tts, gtts, librosa, sklearn, huggingface_hub
print('imports OK, huggingface_hub', huggingface_hub.__version__)" """)
if NEEDS_XTTS and not os.path.exists("/tmp/xtts/bin/python"):
    sh(f"{sys.executable} -m pip install -q uv")
    sh("uv venv -q /tmp/xtts --python 3.11 || uv venv -q /tmp/xtts")
    sh("uv pip install -q --python /tmp/xtts/bin/python torch==2.5.1 torchaudio==2.5.1 coqui-tts==0.25.3 "
       "transformers==4.46.2 numpy==1.26.4 soundfile librosa 'click==8.1.8'")
    sh("/tmp/xtts/bin/python -c 'import TTS, torch; print(\"xtts env OK\", TTS.__version__, torch.cuda.is_available())'")
log("deps ready")

# ---- data from earlier stages: each earlier kernel's output contains data_*.tar archives
os.makedirs("/tmp/vsin", exist_ok=True)
for t in sorted(glob.glob("/kaggle/input/**/data_*.tar", recursive=True)):
    log(f"unpacking {t}")
    with tarfile.open(t) as tf:
        tf.extractall("/tmp/vsin", filter="data")
env = {**os.environ, "VS_DATA": f"{W}/data", "VS_DL": "/tmp/dl", "VS_RES": f"{W}/results",
       "VS_IN": "/tmp/vsin/data", "VS_XTTS_PY": "/tmp/xtts/bin/python", "COQUI_TOS_AGREED": "1",
       "PYTHONUNBUFFERED": "1", "VS_PART": PART or "AB", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TQDM_DISABLE": "1"}
try:
    sh(f"cd /tmp/src && {sys.executable} {STAGE}.py 2>&1 | tee {W}/log_{STAGE}.txt; exit ${{PIPESTATUS[0]}}",
       env=env, executable="/bin/bash")
    log("stage OK")
finally:
    # pack this stage's data so later stages can mount it (keeps the output file count small)
    for sub in ("real", "fake", "features"):
        d = f"{W}/data/{sub}"
        if os.path.isdir(d) and any(os.scandir(d)):
            with tarfile.open(f"{W}/data_{sub}.tar", "w") as tf:
                tf.add(d, arcname=f"data/{sub}")
            shutil.rmtree(d)
            log(f"packed data_{sub}.tar")
    log("done")
