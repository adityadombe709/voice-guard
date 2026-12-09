"""Select genuine speech from FLEURS (en/hi/mr) and LibriSpeech test-clean.

FLEURS train / dev / test partitions are speaker-disjoint, so we use
train -> training, dev -> validation, test -> test.
LibriSpeech test-clean (40 speakers, labelled) is used for speaker
verification and for the simulated-call experiments.
Usage: python research/src/prepare_real.py [fleurs-split ...] [libri]
"""
import csv
import io
import sys
import tarfile

import numpy as np
import soundfile as sf

from common import DL, REAL, SEED, save

LANGS = {"en_us": "en", "hi_in": "hi", "mr_in": "mr"}
N = {"train": 700, "dev": 160, "test": 400}
OUT_SPLIT = {"train": "train", "dev": "val", "test": "test"}


def fleurs(split):
    rows_out = []
    for lc, lang in LANGS.items():
        rng = np.random.default_rng(SEED)
        rows = list(csv.reader(open(DL / "fleurs" / lc / f"{split}.tsv", encoding="utf8"), delimiter="\t",
                               quoting=csv.QUOTE_NONE))
        rows = [r for r in rows if 3.0 <= int(r[5]) / 16000 <= 15.0]
        idx = rng.permutation(len(rows))[: N[split]]
        keep = {rows[i][1]: rows[i] for i in idx}
        tf = tarfile.open(DL / "fleurs" / lc / f"{split}.tar.gz")
        for m in tf:
            name = m.name.split("/")[-1]
            if not m.isfile() or name not in keep:
                continue
            y, sr = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype="float32")
            r = keep[name]
            fid = f"{lang}_{name[:-4]}"
            save(REAL / OUT_SPLIT[split] / f"{fid}.wav", y if y.ndim == 1 else y.mean(1))
            rows_out.append(dict(id=fid, split=OUT_SPLIT[split], lang=lang, label="real", gen="human",
                                 speaker="", sent=r[0], gender=r[6], text=r[2],
                                 path=f"real/{OUT_SPLIT[split]}/{fid}.wav"))
        print(split, lang, sum(1 for x in rows_out if x["lang"] == lang))
    return rows_out


def libri(part="test-clean", per_spk=20):
    """test-clean: evaluation speakers (enrolment, calls, clones). dev-clean: calibration speakers."""
    tag = "libri" if part == "test-clean" else "libridev"
    rows_out = []
    tf = tarfile.open(DL / f"{part}.tar.gz")
    texts, audio = {}, {}
    for m in tf:
        if not m.isfile():
            continue
        if m.name.endswith(".trans.txt"):
            for line in tf.extractfile(m).read().decode().splitlines():
                k, t = line.split(" ", 1)
                texts[k] = t.capitalize()
        elif m.name.endswith(".flac"):
            audio[m.name.split("/")[-1][:-5]] = tf.extractfile(m).read()
    by_spk = {}
    for k in audio:
        by_spk.setdefault(k.split("-")[0], []).append(k)
    rng = np.random.default_rng(SEED)
    for spk, ks in sorted(by_spk.items()):
        ks = [k for k in sorted(ks) if 3.0 <= sf.info(io.BytesIO(audio[k])).duration <= 15.0]
        for k in rng.permutation(ks)[:per_spk]:
            y, _ = sf.read(io.BytesIO(audio[k]), dtype="float32")
            save(REAL / tag / f"lib_{k}.wav", y)
            rows_out.append(dict(id=f"lib_{k}", split=tag, lang="en", label="real", gen="human", speaker=spk,
                                 sent="", gender="", text=texts[k], path=f"real/{tag}/lib_{k}.wav"))
    print(tag, len(rows_out), "speakers", len(by_spk))
    return rows_out


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        rows = libri() if arg == "libri" else libri("dev-clean", 10) if arg == "libridev" else fleurs(arg)
        out = REAL / f"manifest_{arg}.csv"
        with open(out, "w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
