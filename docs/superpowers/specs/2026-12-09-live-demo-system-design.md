# Live Demo System — Design

Date: 2026-12-09 · Status: draft for approval (rev. 2: native-only first; Docker and voice cloning deferred)

## 1. Intent

The research pipeline (detector, speaker verification, risk engine) is built and measured; the paper's numbers come
from it. What does not exist yet is the working system the paper describes in Sections III–IV: live audio streamed to a
FastAPI service, a React/Next.js dashboard with a live risk score, voice enrolment, PostgreSQL storage that keeps
embeddings but never raw call audio, and Docker deployment.

**Purpose:** a live demonstration in front of the project guide and examiners, and making the paper's system claims
true. Success = in a 5–10 minute demo, the examiners watch a genuine team member's call stay Low/Moderate, a cloned
voice of that same team member go Critical within ~2 s, and they can speak into the mic themselves without a false
alarm.

## 2. Goals, non-goals, anti-goals

Goals
- Live scoring from the browser microphone, updated every 0.5 s hop (L = 2 s, H = 0.5 s), using the paper's pipeline:
  preprocessing → XLS-R layer-6 detector → calibration (τ) → EMA (λ) → ECAPA speaker match → prosody → context →
  risk score R (Eq. 6) → level with context-lowered thresholds (Eq. 7) → recommended action (Table I).
- Scripted demo scenarios streamed through the same engine at real-time pace: genuine team member, XTTS clone of a team
  member, unknown synthetic voice (edge-tts), Hindi/Marathi samples.
- Voice enrolment of trusted speakers (M = 3 utterances) from the browser.
- Call history, per-window score history and an incident log, persisted.
- Runs natively on the demo laptop with one command (uvicorn + Next.js, SQLite, Apple GPU via MPS).
- ML stays improvable after the system is built (§5.8).

Non-goals
- Telecom/SIP integration, real phone numbers, multi-tenant accounts, authentication beyond a single demo operator,
  mobile apps, production hardening.
- Docker / PostgreSQL deployment in this phase (deferred, §8). The storage layer stays database-agnostic so it can be
  added later without rewrites.
- Changing the paper's measured results. The demo model is a separate, retrained model (§5); the paper keeps citing the
  paper model's numbers.

Anti-goals (failure even if it "works")
- False alarms on examiners' or team members' live genuine speech.
- The demo depending on venue internet.
- The UI showing any number that is not computed live or measured.
- Raw call audio written to disk or database.

## 3. Constraints

- Demo laptop: Apple M4 (CPU ~91 ms/window, MPS ~46 ms/window measured). Real-time budget is 500 ms/window.
- No heavy training on the laptop: retraining and XTTS cloning run on Kaggle (existing `kaggle/kk.py` tooling).
- Kaggle token stays in `~/.kaggle`, never in the repo. `data/` (5.8 GB) is not committed.
- XTTS-v2 is under the Coqui non-commercial licence (approved earlier); clones are of consenting team members only.
- Offline at the venue: XLS-R (~1.2 GB) and ECAPA weights are pre-downloaded to the local cache before demo day.

## 4. Approaches considered

1. **FastAPI + Next.js dashboard; SQLAlchemy over SQLite (native) or PostgreSQL (Docker); Docker Compose.**
   Matches the paper's stack. **Chosen by the team; this phase is the native (SQLite) half, Docker comes later.**
2. FastAPI serving a single static page, SQLite only. Least work; contradicts the paper and looks less polished.
3. Docker + PostgreSQL only. Exactly the paper; demo fails if Docker misbehaves on the day.

## 5. Design

### 5.1 Repository layout (git initialised as step 0)

```
research/        existing src/ pipeline (moved), kaggle/ tooling, figures
results/         measured results (kept, small)
paper/           docx builder + v2 paper
models/          exported demo model (small .npz + config.yaml), committed
backend/         FastAPI app (vsguard package), tests
frontend/        Next.js + TypeScript dashboard
demo_audio/      scenario clips (team recordings held out from training, clones, TTS) — gitignored, fetched by script
README.md, docs/   (docker-compose.yml added in the later phase)
```
Commits: (1) research pipeline, (2) Kaggle tooling, (3) results + figures, (4) paper builder + v2, then feature work.
`.gitignore`: `data/`, `.venv/`, `kaggle/out/`, `*.log`, `demo_audio/`, `recordings/`, `node_modules/`, `.next/`,
`__pycache__/`, `.env`.

### 5.2 Team voice recordings

- A small `research/record.py` (CLI, sounddevice) on the demo laptop mic: each member reads ~25 varied prompts
  (~3 min), saved as 16 kHz mono WAV under `recordings/<member>/` (gitignored, uploaded to a private Kaggle dataset).
- Split per member: 60% training genuine, 3 clips for enrolment, rest held out for the demo's "genuine caller" scenario.
- Consent: each member's recordings and clones are used only for this project.

### 5.3 Demo model export (Kaggle)

New stage `stage5_export.py`, run on Kaggle T4:
- Genuine data added to the paper training set: LibriSpeech train-clean-100 (subset, ~40 speakers, disjoint from the
  test-clean evaluation speakers) and the team's training recordings (clean + augmented, as in the paper).
- Synthetic data added: XTTS-v2 clones of those LibriSpeech speakers, keeping classes balanced. Clones of team members
  (approved by the team, done later, §8) are added in a second export when available.
- Train the same logistic-regression head on XLS-R layer 6; refit τ; keep λ = 0.1; recompute θ on dev-clean and the
  prosody reference/δ.
- Report, before using it: FLEURS test EER/FPR (must stay close to the paper model), LibriSpeech test-clean genuine
  specificity (target ≥ 95%, was 73.84%), held-out team recordings false-alarm rate, team-clone recall.
- Export `models/detector.npz` (μ, σ, w, b) and `models/config.yaml` (τ, λ, θlo, θhi, prosody μ/Σ⁻¹, δ, weights,
  thresholds, β, context table, encoder name + layer).

### 5.4 Backend (`backend/vsguard`)

- `engine/`: ported from `research/src/common.py` + `extract.py` (single source; research code imports from it where
  practical). Loads XLS-R truncated at layer 6, ECAPA-TDNN (SpeechBrain), prosody (parselmouth), head + config.
  Device: MPS if available, else CPU.
- `stream.py` — per-call session state: ring buffer, emits a window every 0.5 s once 2 s are buffered; per window:
  loudness normalisation, spectral gating, VAD speech ratio (windows with < 30% speech are scored "silence" and not fed
  to the EMA), features → p, q (EMA), running-mean S → r_spk, r_pro, r_ctx → R, level, action. Inference runs in a
  worker thread so the event loop keeps receiving audio.
- API
  - `WS /ws/call`: client sends `start` JSON (source, claimed speaker id or none, context: known caller, request
    none/info/otp/money, urgency low/high), then binary Int16 16 kHz mono frames; `context` updates mid-call allowed;
    `stop`. Server sends per-hop JSON `{t, p, q, S, r_spk, r_pro, r_ctx, R, level, action, speech}` and a final summary.
  - `POST /api/scenarios/{id}/play` → same WS stream fed from a server-side file at real-time pace (so it looks
    identical to a live call); `GET /api/scenarios`.
  - `GET/POST/DELETE /api/speakers` (enrol from 3 uploaded clips → stores only the 192-d embedding; audio discarded).
  - `GET /api/calls`, `GET /api/calls/{id}` (window history), `GET /api/incidents`, `GET /api/health`.
- Storage: SQLAlchemy 2; `DATABASE_URL` → SQLite file now (PostgreSQL later by changing the URL only). Tables: `speakers`, `calls`,
  `window_scores`, `incidents` (created for High/Critical). No audio columns anywhere.

### 5.5 Frontend (`frontend/`, Next.js App Router + TypeScript)

- **Live call** page: source selector (Microphone / scenario list), claimed caller dropdown (enrolled speakers or
  "unknown"), context controls (known caller, request type, urgency); big risk gauge 0–100 with level colour and the
  Table I action; timeline chart of R and smoothed q with the (context-lowered) threshold lines; four evidence bars
  (synthetic, speaker mismatch, prosody, context); "speech detected" indicator.
- **Enrol** page: record 3 clips in the browser (or upload), name, consent checkbox.
- **History** page: past calls, peak level, incidents; click to see the timeline.
- Mic: `getUserMedia` → AudioWorklet that downsamples to 16 kHz Int16 and sends 100 ms frames over the WebSocket.

### 5.6 Running it (native)

- `scripts/run_demo.sh`: starts uvicorn (MPS) and `next start`, SQLite at `backend/vsguard.db`, opens the dashboard.
- `scripts/prefetch_models.py`: downloads XLS-R and ECAPA weights into the local cache so the demo runs offline.
- README with setup, the demo script (order of scenarios, what to say), and troubleshooting.

### 5.7 Testing

- Unit: risk equations (4)–(7) against hand-computed values; windowing/hop timing; context table; DB models.
- Parity: backend engine scores on ~20 fixed test clips match the research pipeline's scores (paper model) within 1e-3.
- API: enrol → call → incident flow over WebSocket with a test client.
- Demo rehearsal checklist: every scenario reaches the expected level; 2 minutes of live mic speech from each member
  produces no High/Critical.

### 5.8 Improving the ML later

- The engine reads everything model-specific from `models/` (`detector.npz`, `config.yaml` with a `model_version`).
  Retraining the head, re-tuning τ/λ/θ/weights/thresholds or adding data = new files, no code change.
- Bigger changes (other encoder or layer, fine-tuning XLS-R, a second detector in an ensemble) stay inside
  `vsguard/engine/` behind one interface: `score(window) -> p_synthetic` plus `embed(window) -> speaker embedding`.
- Every candidate model goes through `research/src/evaluate_model.py` (FLEURS test EER/FPR, LibriSpeech genuine
  specificity, held-out team false alarms, clone recall) and the demo rehearsal checklist before replacing the live one.
  The dashboard shows the active `model_version`.

## 6. Order of work

0. Git init, restructure, commits.  1. Recording script → team records.  2. Backend engine + API with the paper model
(exported first from a quick Kaggle run without team data, so work isn't blocked).  3. Frontend.  4. Stage 5 export with
team + LibriSpeech data → swap model.  5. README, run script, rehearsal.

## 8. Later phases (out of scope now)

- Voice clones of team members (consent given; to be done once recordings exist) → second model export + the
  "cloned teammate" demo scenario.
- Docker Compose with PostgreSQL (backend on CPU in the container, ~90–100 ms/window).

## 7. Left to the builder

Visual styling, chart library (Recharts proposed), exact VAD speech-ratio threshold (start 30%, tune in rehearsal),
prompt list for recordings, file names.
