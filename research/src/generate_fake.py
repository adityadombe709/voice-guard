"""Generate synthetic speech for every split, paired with the genuine sentences.

Generators
  seen (train/val/test): edge-tts (neural cloud TTS), MMS-TTS (VITS), XTTS-v2 (zero-shot cloning, en/hi)
  unseen (test only)   : gTTS (concatenative/neural Google TTS)
English edge-tts voices are disjoint between train/val and test (unseen synthetic voices).
Usage: python research/src/generate_fake.py plan|edge|mms|gtts [split ...]
XTTS rows are synthesised by research/src/generate_xtts.py in the separate .venv-xtts.
"""
import asyncio
import csv
import sys
import time
import zlib

import numpy as np

from common import DATA, FAKE, REAL, SEED, load, resolve, save

EDGE = {
    "en": {"trainval": ["en-US-AriaNeural", "en-US-GuyNeural", "en-GB-SoniaNeural", "en-IN-PrabhatNeural",
                        "en-AU-NatashaNeural", "en-US-ChristopherNeural"],
           "test": ["en-US-JennyNeural", "en-GB-RyanNeural", "en-IN-NeerjaNeural", "en-CA-LiamNeural",
                    "en-US-EricNeural"]},
    "hi": {"trainval": ["hi-IN-MadhurNeural", "hi-IN-SwaraNeural"], "test": ["hi-IN-MadhurNeural", "hi-IN-SwaraNeural"]},
    "mr": {"trainval": ["mr-IN-AarohiNeural", "mr-IN-ManoharNeural"], "test": ["mr-IN-AarohiNeural", "mr-IN-ManoharNeural"]},
}
MIX = {"en": {"edge": .4, "mms": .3, "xtts": .3}, "hi": {"edge": .4, "mms": .3, "xtts": .3}, "mr": {"edge": .55, "mms": .45}}
N_UNSEEN = 150
FIELDS = ["id", "split", "lang", "label", "gen", "speaker", "sent", "gender", "text", "path", "voice", "ref"]


def read(p):
    return list(csv.DictReader(open(p, encoding="utf8")))


def plan(split):
    real = read(REAL / f"manifest_{ {'train': 'train', 'val': 'dev', 'test': 'test'}[split] }.csv")
    rng = np.random.default_rng(SEED + zlib.crc32(split.encode()) % 1000)
    out = []
    for lang in ("en", "hi", "mr"):
        rr = [r for r in real if r["lang"] == lang]
        gens = list(MIX[lang])
        probs = np.array([MIX[lang][g] for g in gens])
        assign = rng.choice(gens, size=len(rr), p=probs / probs.sum())
        voices = EDGE[lang]["test" if split == "test" else "trainval"]
        for i, (r, g) in enumerate(zip(rr, assign)):
            fid = f"{g}_{r['id']}"
            ref = rr[(i + 7) % len(rr)]["path"] if g == "xtts" else ""   # clone a *different* real speaker/utterance
            out.append(dict(r, id=fid, label="fake", gen=g, path=f"fake/{split}/{fid}.wav",
                            voice=voices[i % len(voices)] if g == "edge" else "", ref=ref))
        if split == "test":
            for r in [rr[j] for j in rng.permutation(len(rr))[:N_UNSEEN]]:
                fid = f"gtts_{r['id']}"
                out.append(dict(r, id=fid, label="fake", gen="gtts", path=f"fake/{split}/{fid}.wav", voice="", ref=""))
    with open(FAKE / f"manifest_{split}.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    print(split, {g: sum(r["gen"] == g for r in out) for g in ("edge", "mms", "xtts", "gtts")})


def plan_libri():
    """Attack material: XTTS clones of each enrolled LibriSpeech test-clean speaker.
    Enrolment = first 3 utterances of the speaker; the attacker clones from enrolment utterance #0
    (a few seconds of the victim's speech) and speaks the text of the speaker's other utterances."""
    real = read(REAL / "manifest_libri.csv")
    by = {}
    for r in real:
        by.setdefault(r["speaker"], []).append(r)
    out = []
    for spk, rr in sorted(by.items()):
        for j, r in enumerate(rr[3:9]):
            fid = f"xtts_clone_{spk}_{j}"
            out.append(dict(r, id=fid, label="fake", gen="xtts", path=f"fake/libri/{fid}.wav", voice="",
                            ref=rr[0]["path"]))
    with open(FAKE / "manifest_libri.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    print("libri clones planned", len(out))


def todo(split, gen):
    rows = [r for r in read(FAKE / f"manifest_{split}.csv") if r["gen"] == gen]
    return [r for r in rows if not resolve(r["path"]).exists()]


def run_edge(split):
    import edge_tts

    rng = np.random.default_rng(SEED)

    async def one(r, sem):
        async with sem:
            mp3 = FAKE / "tmp" / f"{r['id']}.mp3"
            mp3.parent.mkdir(exist_ok=True)
            rate = f"{int(rng.integers(-10, 11)):+d}%"
            err = None
            for attempt in range(4):
                try:
                    await edge_tts.Communicate(r["text"], r["voice"], rate=rate).save(str(mp3))
                    save(DATA / r["path"], load(mp3))
                    mp3.unlink()
                    return
                except Exception as ex:  # network hiccup
                    err = ex
                    await asyncio.sleep(2 + attempt * 3)
            print("edge failed", r["id"], repr(err)[:200], flush=True)

    async def main(rows):
        sem = asyncio.Semaphore(6)
        await asyncio.gather(*(one(r, sem) for r in rows))

    rows = todo(split, "edge")
    asyncio.run(main(rows))
    print("edge", split, len(rows))


def run_mms(split):
    import torch
    from transformers import AutoTokenizer, VitsModel

    rows = todo(split, "mms")
    code = {"en": "eng", "hi": "hin", "mr": "mar"}
    for lang in ("en", "hi", "mr"):
        rr = [r for r in rows if r["lang"] == lang]
        if not rr:
            continue
        tok = AutoTokenizer.from_pretrained(f"facebook/mms-tts-{code[lang]}")
        m = VitsModel.from_pretrained(f"facebook/mms-tts-{code[lang]}").eval()
        torch.manual_seed(SEED)
        for r in rr:
            with torch.no_grad():
                y = m(**tok(r["text"], return_tensors="pt")).waveform[0].numpy()
            save(DATA / r["path"], y, m.config.sampling_rate)
            # store at 16 kHz like everything else
            save(DATA / r["path"], load(DATA / r["path"]))
        print("mms", split, lang, len(rr))


def run_gtts(split):
    from gtts import gTTS

    rows = todo(split, "gtts")
    for r in rows:
        mp3 = FAKE / "tmp" / f"{r['id']}.mp3"
        mp3.parent.mkdir(exist_ok=True)
        for attempt in range(5):
            try:
                gTTS(r["text"], lang=r["lang"], tld="co.in").save(str(mp3))
                save(DATA / r["path"], load(mp3))
                mp3.unlink()
                break
            except Exception:
                time.sleep(5 * (attempt + 1))
        time.sleep(0.3)
    print("gtts", split, len(rows))


if __name__ == "__main__":
    step, splits = sys.argv[1], sys.argv[2:]
    for s in splits:
        if step == "plan" and s == "libri":
            plan_libri()
            continue
        {"plan": plan, "edge": run_edge, "mms": run_mms, "gtts": run_gtts}[step](s)
