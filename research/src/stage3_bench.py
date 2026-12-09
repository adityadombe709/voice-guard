"""Stage 3 (Kaggle GPU): public benchmarks for Table III.

ASVspoof 2019 LA (train + eval) and In-the-Wild [Mueller et al. 2022], read straight from the
zip archives. Features: the proposed backbone at the layer chosen on our validation set (stage 2).
Each utterance -> up to 4 windows of 2 s (hop 1 s), same pre-processing as the live pipeline.
"""
import csv
import glob
import json
import os
import subprocess
import time
import zipfile

import extract as X
from common import DL, RES

SMOKE = os.environ.get("VS_SMOKE") == "1"
LA_URL = "https://datashare.ed.ac.uk/bitstream/handle/10283/3336/LA.zip"
ITW_URL = "https://owncloud.fraunhofer.de/index.php/s/JZgXh0JEAF0elxa/download"
META = ("label", "gen", "speaker", "split", "cond_name", "win")


def fetch(url, out):
    if not os.path.exists(out):
        print("downloading", url, flush=True)
        print("downloading", out, flush=True)
        subprocess.run(["curl", "-sSL", "--retry", "8", "-C", "-", "-o", out + ".part", url], check=True)
        os.rename(out + ".part", out)


def layer_choice():
    hits = glob.glob("/kaggle/input/**/layer_search.json", recursive=True) + [str(RES / "layer_search.json")]
    ls = json.load(open(next(h for h in hits if os.path.exists(h))))
    prop = ls["proposed"]
    return prop, int(ls["best"][prop]["feat"].split("_L")[1]), ls


def la_root():
    """ASVspoof 2019 LA: Kaggle mirror awsaf49/asvpoof-2019-dataset (official layout) if attached."""
    hits = glob.glob("/kaggle/input/**/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt", recursive=True)
    if hits:
        return os.path.dirname(os.path.dirname(hits[0]))
    z = str(DL / "LA.zip")
    fetch(LA_URL, z)
    d = str(DL / "LA_unzipped")
    if not os.path.isdir(d):
        zipfile.ZipFile(z).extractall(d)
    return os.path.dirname(os.path.dirname(glob.glob(f"{d}/**/ASVspoof2019.LA.cm.train.trn.txt", recursive=True)[0]))


def la_items(base):
    out = {}
    for part, proto in (("train", "train.trn"), ("eval", "eval.trl")):
        p = f"{base}/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{proto}.txt"
        rows = [line.split() for line in open(p) if line.strip()]
        if SMOKE:
            rows = rows[:20] + rows[-20:]
        its = []
        for spk, utt, _, att, key in rows:
            its.append(dict(path=f"{base}/ASVspoof2019_LA_{part}/flac/{utt}.flac", clip=utt, key=f"la_{utt}",
                            cond={"type": "clean"}, policy="first", win=2.0,
                            label="real" if key == "bonafide" else "fake", gen=att, speaker=spk,
                            split=f"la_{part}", cond_name="clean"))
        out[part] = its
        RES.mkdir(parents=True, exist_ok=True)
        with open(RES / f"la_{part}_protocol.txt", "w") as f:
            f.write("\n".join(" ".join(r) for r in rows))
    for n in glob.glob(f"{base}/ASVspoof2019_LA_asv_scores/*eval*.txt"):
        open(RES / os.path.basename(n), "w").write(open(n).read())
        print("ASV scores:", os.path.basename(n), flush=True)
    return out


def itw_zip():
    """In-the-Wild: Kaggle mirror abdallamohamed312/in-the-wild-dataset is the official zip (file 'download')."""
    for h in glob.glob("/kaggle/input/**/*in-the-wild*/**", recursive=True):
        if os.path.isfile(h) and zipfile.is_zipfile(h):
            return h
    z = str(DL / "itw.zip")
    fetch(ITW_URL, z)
    return z


def itw_items(z):
    zf = zipfile.ZipFile(z)
    meta = next(n for n in zf.namelist() if n.endswith("meta.csv"))
    rows = list(csv.DictReader(zf.read(meta).decode().splitlines()))
    if SMOKE:
        rows = rows[:20]
    base = os.path.dirname(meta)
    return [dict(path=f"{z}::{base}/{r['file']}", clip=r["file"], key=f"itw_{r['file']}", cond={"type": "clean"},
                 policy="first", win=2.0, label="real" if r["label"].startswith("bona") else "fake", gen="itw",
                 speaker=r["speaker"], split="itw", cond_name="clean") for r in rows]


def main():
    t0 = time.time()
    prop, layer, _ = layer_choice()
    print("proposed backbone", prop, "layer", layer, flush=True)
    os.makedirs(DL, exist_ok=True)
    enc = X.Encoders([prop], layers={prop: [layer]})
    parts = la_items(la_root())
    X.run("la_train", parts["train"], enc, meta_cols=META, want_hand=False, want_pros=False)
    X.run("la_eval", parts["eval"], enc, meta_cols=META, want_hand=False, want_pros=False)
    print(f"LA done {(time.time() - t0) / 60:.1f} min", flush=True)
    try:
        X.run("itw", itw_items(itw_zip()), enc, meta_cols=META, want_hand=False, want_pros=False)
    except Exception as e:  # keep LA results even if the ITW host fails
        print("In-the-Wild failed:", repr(e), flush=True)
    print(f"stage 3 finished in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
