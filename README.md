# Real-Time Voice Cloning Fraud Detection

B.E. project (MMCOE, Pune): real-time detection of voice-cloning impersonation through multi-signal risk fusion.
Four signals are fused into one 0–100 risk score on every 0.5 s of a call: synthetic-speech detection, speaker
verification, prosody and call context. The score maps to the four response levels of the paper (Table I).

| Folder | Contents |
|---|---|
| `backend/` | `vsguard`: streaming engine (the paper's pipeline), FastAPI REST and WebSocket API, SQLite store |
| `frontend/` | Next.js dashboard: live call, voice enrolment, call history |
| `scripts/` | Demo run script, rehearsal checks, model download and prefetch, scenario builder |
| `models/` | Exported detector bundles; `models/ACTIVE` names the one the server loads |
| `research/` | Data preparation, synthesis, experiments (paper), Kaggle tooling, team voice recorder |
| `results/`, `paper/` | Measured results and figures; builder for the paper |
| `docs/` | Design spec and implementation plan of the live system |

## How it works

```
microphone / scenario audio ──16 kHz PCM over WebSocket──▶ analysis server (:8765)
   every 0.5 s, on the last 2 s:  loudness + denoise ─▶ VAD (skip silence)
     ├─ XLS-R layer 6 ─▶ logistic head ─▶ calibrated p ─▶ EMA q      (synthetic voice)
     ├─ ECAPA embedding ─▶ similarity to the claimed speaker      (speaker mismatch)
     ├─ 6 prosody features ─▶ Mahalanobis distance                (prosody anomaly)
     └─ caller known? request? urgency?                           (call context)
   R = weighted fusion ×100 ─▶ level (thresholds lowered by risk of the context) ─▶ action
dashboard (:3000) ◀── hop messages ── gauge, evidence bars, timeline; every call stored in history
```

All weights, thresholds and calibration values come from `models/<version>/config.yaml`, written by the Kaggle
export (`research/src/stage5_export.py`). Nothing is tuned by hand in the live system.

## Setup (once, with internet)

Needs Python 3.12, Node 22.12+ and about 3 GB of disk for the speech models. Apple Silicon uses the GPU (MPS);
other machines fall back to the CPU.

```bash
git clone <this repo> && cd voice-guard
scripts/setup.sh            # .venv with tested versions, dashboard packages, pretrained models
```

`scripts/setup.sh --research` also installs what `research/`, `paper/` and the `scripts/pull_*.sh` downloads need;
the channel experiments also need `ffmpeg` on the PATH. The same steps by hand:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e "backend[dev]" -c constraints.txt   # tested versions
(cd frontend && npm ci)
.venv/bin/python scripts/prefetch_models.py     # downloads XLS-R, ECAPA (and checks Silero VAD)
```

### What is in the repository and what is downloaded

| Part | Where it comes from |
|---|---|
| Trained detector (`models/paper-v1/`: head, calibration, fusion weights) | In the repository |
| Demo scenario audio (`demo_audio/`, 4 MB) | In the repository |
| XLS-R 300M (`facebook/wav2vec2-xls-r-300m`), ECAPA (`speechbrain/spkrec-ecapa-voxceleb`) | Hugging Face, by `prefetch_models.py`, pinned to the tested revisions (`backend/vsguard/engine/features.py`) |
| Silero VAD | Bundled in the `silero-vad` pip package |
| Research corpus (`data/`, about 6 GB), XTTS clones | Not in the repository: rebuilt by `research/` and the Kaggle scripts |

`demo_audio/` holds the scenarios that ship with the repository: genuine LibriSpeech speech (speaker 1221, CC BY 4.0),
genuine Hindi speech from FLEURS (CC BY 4.0), and Microsoft Edge neural TTS output (`edge-tts`). The *Cloned voice asks for money* and *Synthetic Marathi voice*
scenarios need the research audio: with `data/` present, `scripts/pull_demo_audio.sh` fetches the XTTS clones from
Kaggle and `scripts/build_scenarios.py` rebuilds `demo_audio/`.

## Run the demo

```bash
scripts/run_demo.sh
```

It checks the models are cached, builds the dashboard if needed, starts both servers and opens
http://localhost:3000. It works with Wi-Fi off. Ctrl-C stops everything.

Before every demo, with the demo running, rehearse in a second terminal:

```bash
.venv/bin/python scripts/rehearse.py                    # every scenario behaves as labelled, p95 < 500 ms
.venv/bin/python scripts/rehearse.py --team recordings  # also: each teammate's held-out clips raise no alert
```

It prints PASS/FAIL per scenario and the per-window processing time, and exits non-zero on any failure.

## Demo script

About 8 minutes. Keep the **Live call** page open; the right side shows the score, the level with its action and
the four evidence bars; the chart below shows the risk score and the synthetic probability over time.

1. **Genuine caller, known number.** Scenario *Genuine enrolled caller* (or a teammate speaking live, claiming
   themselves). *Say:* the voice matches the enrolled profile, the detector sees real speech, the context is
   harmless, so the level stays Low.
2. **Same genuine caller, urgent money request.** Scenario *Genuine caller asks for money*, or switch Request to
   *Money transfer* and Urgency to *Urgent* during the call. *Say:* nothing about the voice changed, but the context
   lowers the thresholds (Eq. 7): the system asks for secondary verification. This is the cost of caution.
3. **Cloned voice of an enrolled person.** Scenario *Cloned voice asks for money* (XTTS clone of the enrolled
   speaker). *Say:* the synthetic-voice bar rises within a few seconds; the call reaches Critical, the action is to
   block or hold and log the incident.
4. **Unknown synthetic voice.** Scenario *Unknown synthetic voice asks for an OTP*: a TTS system the detector never
   saw in training, from an unknown number. *Say:* no speaker profile to compare, so the speaker weight is
   redistributed; the detector alone drives it to Critical.
5. **Examiner speaks live.** Source *Microphone*, caller *Unknown*, context harmless. Let the examiner talk for
   10–15 s. Then open **History** and the call's detail page: the stored timeline and incidents.

If asked "what fails": the paper's detector was trained on LibriSpeech-style recordings, and on real speech from
other microphones it raises false alarms (in streaming it flagged about 35 % of genuine LibriSpeech windows and
20 % of FLEURS windows). That is why the demo model is retrained with the team's own recordings (below).

## Enrol voices

**Enrol voices** page: a name, three clips (record about 5–10 s each, or upload), and the consent box. The server
rejects clips with under 1 s of speech and says why. Enrolled voices are listed and can be deleted.

## Improve the model with the team's voices

1. Each member records about 30 prompts (about 3 minutes):
   `.venv/bin/python research/record.py <name>` → `recordings/<name>/NN.wav` and `split.json`
   (60 % train, 3 enrol, rest held out for the demo).
2. Training and export run on Kaggle (never on this laptop); then `scripts/pull_model.sh <version>` installs
   `models/<version>/`.
3. Point `models/ACTIVE` at the new version (or set `VSGUARD_MODEL=models/<version>`), restart, and rehearse with
   `--team recordings`. To go back, write the old version into `models/ACTIVE`.

## Troubleshooting

| Problem | Fix |
|---|---|
| "Microphone permission was denied" | Click the lock icon in the address bar, allow the microphone, reload. Use `localhost`, not an IP address. |
| "port 8765/3000 is already in use" | Another copy is running: stop it (`lsof -iTCP:8765 -sTCP:LISTEN` shows which), or close `npm run dev`. |
| "models are not cached yet" | Run `scripts/prefetch_models.py` once with internet. |
| Slow windows (p95 near 500 ms) | Close other heavy apps. `VSGUARD_DEVICE=cpu` forces the CPU if MPS misbehaves; it is slower. |
| Dashboard says the server is not reachable | Start with `scripts/run_demo.sh`, not only the frontend. |

## Privacy

Team recordings, the database and model caches stay on this laptop and are excluded from git
(`recordings/`, `*.db`, `models/cache/`). `demo_audio/` is committed and holds only public-corpus and synthetic
speech; do not rebuild it from teammates' recordings before pushing. Only 192-number voice embeddings are stored for
enrolled speakers, not their audio, and only with the consent box ticked. Delete a speaker on the Enrol page;
delete `backend/vsguard.db` to clear all history. Clone voices only of people who agreed to it.

## Development

```bash
(cd backend && ../.venv/bin/python -m pytest)            # fast tests
(cd backend && ../.venv/bin/python -m pytest -m slow)    # parity with the research pipeline (loads real models)
(cd frontend && npm test && npx tsc --noEmit)
```

During development run `uvicorn --factory vsguard.main:create_app --port 8765` in `backend/` and `npm run dev` in
`frontend/`. Design: `docs/superpowers/specs/2026-12-09-live-demo-system-design.md`.

## License

Code: MIT (`LICENSE`). The audio in `demo_audio/` keeps its source licences (LibriSpeech and FLEURS: CC BY 4.0), and
the pretrained models and research corpora keep theirs.
