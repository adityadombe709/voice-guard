"""Corpus statistics (Table: dataset composition). Writes RES/dataset_stats.json."""
import csv
import json

import soundfile as sf

from common import FAKE, REAL, RES, resolve


def rows():
    for d in (REAL, FAKE):
        for m in sorted(d.glob("manifest_*.csv")):
            for r in csv.DictReader(open(m, encoding="utf8")):
                yield r


stats, missing = {}, {}
for r in rows():
    p = resolve(r["path"])
    k = f"{r['split']}|{r['lang']}|{r['label']}|{r['gen']}"
    if not p.exists():
        missing[k] = missing.get(k, 0) + 1
        continue
    s = stats.setdefault(k, {"clips": 0, "sec": 0.0, "speakers": set()})
    s["clips"] += 1
    s["sec"] += sf.info(str(p)).duration
    if r.get("speaker"):
        s["speakers"].add(r["speaker"])
out = {k: {"clips": v["clips"], "hours": round(v["sec"] / 3600, 3), "speakers": len(v["speakers"])}
       for k, v in sorted(stats.items())}
json.dump({"stats": out, "missing": missing}, open(RES / "dataset_stats.json", "w"), indent=1)
tot = sum(v["hours"] for v in out.values())
print(json.dumps(out, indent=1))
print("missing:", missing)
print(f"total hours {tot:.2f}, clips {sum(v['clips'] for v in out.values())}")
