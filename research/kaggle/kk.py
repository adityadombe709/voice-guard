"""Local helper to drive Kaggle.

  python research/kaggle/kk.py code                 # upload/refresh src/ as private dataset <user>/vs-code
  python research/kaggle/kk.py push stage1_data [--after vs-stage1-data ...] [--xtts]
  python research/kaggle/kk.py status stage1_data
  python research/kaggle/kk.py logs stage1_data [N]   # last N log lines
  python research/kaggle/kk.py pull stage1_data       # download outputs to research/kaggle/out/<stage>
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KG = str(ROOT / ".venv/bin/kaggle")
BUILD = ROOT / "research" / "kaggle" / "build"


def user():
    out = subprocess.run([KG, "kernels", "list", "--mine", "--page-size", "1", "--csv"], capture_output=True, text=True).stdout
    return out.splitlines()[1].split(",")[0].split("/")[0]


def slug(stage):
    return "vs-" + stage.replace("_", "-").replace(":", "-").lower()


def run(*a, capture=False):
    r = subprocess.run([KG, *a], capture_output=capture, text=True)
    return r.stdout if capture else r.returncode


def code():
    u = user()
    d = BUILD / "code"
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(ROOT / "research" / "src", d / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    json.dump({"title": "vs-code", "id": f"{u}/vs-code", "licenses": [{"name": "CC0-1.0"}]},
              open(d / "dataset-metadata.json", "w"))
    exists = run("datasets", "status", f"{u}/vs-code", capture=True).strip().lower() == "ready"
    if exists:
        run("datasets", "version", "-p", str(d), "-m", "update", "--dir-mode", "zip")
    else:
        run("datasets", "create", "-p", str(d), "--dir-mode", "zip")


def push(stage, after, xtts, data=()):
    u = user()
    d = BUILD / slug(stage)
    d.mkdir(parents=True, exist_ok=True)
    t = (ROOT / "research" / "kaggle" / "kernel_template.py").read_text()
    (d / "kernel.py").write_text(t.replace("__STAGE__", stage).replace("__XTTS__", str(bool(xtts))))
    json.dump({"id": f"{u}/{slug(stage)}", "title": slug(stage), "code_file": "kernel.py", "language": "python",
               "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
               "dataset_sources": [f"{u}/vs-code", *data], "kernel_sources": [f"{u}/{a}" for a in after],
               "competition_sources": [], "machine_shape": "NvidiaTeslaT4"}, open(d / "kernel-metadata.json", "w"), indent=1)
    run("kernels", "push", "-p", str(d), "--accelerator", "NvidiaTeslaT4")


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    if cmd == "code":
        code()
    elif cmd == "push":
        stage = rest[0]
        after = [rest[i + 1] for i, x in enumerate(rest) if x == "--after"]
        data = [rest[i + 1] for i, x in enumerate(rest) if x == "--data"]
        push(stage, after, "--xtts" in rest, data)
    elif cmd == "status":
        run("kernels", "status", f"{user()}/{slug(rest[0])}")
    elif cmd == "logs":
        out = run("kernels", "logs", f"{user()}/{slug(rest[0])}", capture=True)
        n = int(rest[1]) if len(rest) > 1 else 40
        try:
            out = "".join(e["data"] for e in json.loads(out.strip()))
        except Exception:
            pass
        print("\n".join(out.splitlines()[-n:]))
    elif cmd == "pull":
        o = ROOT / "research" / "kaggle" / "out" / rest[0]
        o.mkdir(parents=True, exist_ok=True)
        run("kernels", "output", f"{user()}/{slug(rest[0])}", "-p", str(o))
