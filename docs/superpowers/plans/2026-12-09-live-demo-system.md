# Live Demo System Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A native (no Docker) live demo on the M4 laptop: browser mic or scripted scenario → FastAPI streaming engine
(the paper's pipeline) → Next.js dashboard with a live risk score, plus enrolment, call history and incidents.

**Architecture:** `backend/vsguard` is a FastAPI app around a streaming `Engine` (XLS-R layer 6 + logistic head,
ECAPA-TDNN, prosody, risk Eqs. 1–7) that loads everything model-specific from `models/<version>/`. The browser sends
16 kHz Int16 PCM over a WebSocket and receives one JSON result per 0.5 s hop. SQLite via SQLAlchemy. Models are
trained/exported on Kaggle by `research/src/stage5_export.py`; the laptop only runs inference.

**Tech Stack:** Python 3.12 (existing `.venv`: torch 2.15, transformers 5.27, speechbrain 1.1.2, silero-vad, noisereduce,
parselmouth, fastapi, uvicorn) + SQLAlchemy 2, PyYAML, soundfile, python-multipart, pytest, httpx; Node 24, Next.js
(App Router, TypeScript), Recharts, Vitest.

**Spec:** `docs/superpowers/specs/2026-12-09-live-demo-system-design.md`

## Global Constraints

- Window L = 2 s, hop H = 0.5 s, 16 kHz mono; detector = XLS-R 300M (`facebook/wav2vec2-xls-r-300m`) layer 6,
  mean+std pooled (2048-d); speaker = `speechbrain/spkrec-ecapa-voxceleb` (192-d, L2-normalised); M = 3 enrolment clips.
- Risk: weights w_s .45, w_v .30, w_p .10, w_c .15 (w_v = 0 and renormalise when no reference); thresholds 25/50/75;
  β = 10; context: unknown caller .35, request none 0 / info .25 / otp .8 / money 1.0, urgency high +.3, clipped to 1.
  These and τ, λ, θ_lo, θ_hi, δ come from `models/<version>/config.yaml`, never hard-coded in engine logic.
- Level actions are Table I's text verbatim (Low: "Allow the call; continue passive monitoring." / Moderate: "Show a
  caution banner and suggest verifying the caller." / High: "Raise an alert; require secondary verification (call back
  on a known number) before any action." / Critical: "Block or hold the call or transaction, notify a trusted contact
  and log the incident.").
- Windows with Silero speech ratio < 0.30 are "silence": not fed to the EMA or the running speaker mean.
- No raw call audio is written to disk or database; enrolment audio is discarded after embedding.
- No heavy training on the laptop: training/export runs on Kaggle via `research/kaggle/kk.py`.
- Never commit `data/`, `.venv/`, recordings, demo audio, `~/.kaggle` contents or `.env`.
- UI shows only live-computed values or values from `models/<version>/report.json`.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Device: MPS if available, else CPU. Real-time budget: per-hop processing < 500 ms.

## Review Focus

1. Speaker silent for the first seconds of a call → no score and no level until the first speech window; silence never
   raises risk (test in Task 6).
2. Browser mic at 44.1 kHz or 48 kHz → audio arrives at the engine as correct 16 kHz (test in Task 10).
3. Browser tab closed or network drop mid-call → call row saved with `ended_at`, peak and final level (test in Task 8).
4. Enrolment with fewer than 3 clips or a clip with < 1 s of speech → HTTP 422 with a readable message (test in Task 8).
5. Mic permission denied / no input device → dashboard shows the error and stays usable (test in Task 10).

---

### Task 0: Git repository and project layout

**Files:**
- Create: `.gitignore`, `README.md` (stub: one paragraph + layout), `models/.gitkeep`
- Move: `src/` → `research/src/`, `kaggle/` → `research/kaggle/`
- Modify: `research/src/common.py:16` (`ROOT = parents[2]`), `research/kaggle/kk.py` (`ROOT = parents[2]`, copies
  `research/src`), `research/kaggle/kernel_template.py` (glob unchanged — still finds `common.py`),
  `research/src/figures.py`, `paper/build_paper.py` (paths to `results/`)

- [ ] **Step 1:** Write `.gitignore`: `data/ .venv/ research/kaggle/out/ research/kaggle/build/ *.log __pycache__/
  *.pyc recordings/ demo_audio/ node_modules/ .next/ .env backend/*.db models/*/parity_audio/ .DS_Store`.
- [ ] **Step 2:** `git init -b main`; move folders with `git mv` after the first add, or plain `mv` before it.
- [ ] **Step 3:** Fix the `ROOT` paths listed above.
- [ ] **Step 4: Verify** `.venv/bin/python -c "import sys; sys.path.insert(0,'research/src'); import common; print(common.DATA)"`
  prints `<repo>/data`; `.venv/bin/python paper/build_paper.py ~/Downloads/p27_research_paper_conference_format.docx
  /private/tmp/x.docx` prints `wrote`; `grep -rl "KGAT\|\"key\"" --include=*.json --include=*.py .` finds nothing
  outside `.venv`.
- [ ] **Step 5:** Commit in four commits: `research: data, feature and experiment pipeline`; `research: Kaggle tooling`;
  `results: measured results and figures`; `paper: docx builder and revised paper`; then `docs: design spec and plan`.
  `git status` clean; `git count-objects -vH` size-pack < 50 MB.

### Task 1: Team recording tool

**Files:**
- Create: `research/record.py`, `research/prompts_en.txt` (30 varied English sentences, conversational + numbers +
  a fake bank/OTP request), `research/tests/test_record.py`

**Interfaces:**
- Produces: `recordings/<member>/<NN>.wav` (16 kHz mono Int16); `split_recordings(files: list[Path], seed: int = 1234)
  -> dict[str, list[Path]]` with keys `train`, `enrol`, `demo`.

- [ ] **Step 1: Failing test** `test_split_recordings`: 30 files → `len(train) == 18`, `len(enrol) == 3`,
  `len(demo) == 9`, disjoint, deterministic for the same seed.
- [ ] **Step 2:** Run `.venv/bin/pytest research/tests/test_record.py -v` → FAIL (import error).
- [ ] **Step 3:** Implement `split_recordings` (60% train rounded down, then 3 enrol, rest demo) and a CLI
  `python research/record.py <member> [--prompts research/prompts_en.txt]`: shows each prompt, Enter to start, Enter to
  stop (`sounddevice`, 16 kHz mono), `r` to redo; writes `split.json` per member. `pip install sounddevice`.
- [ ] **Step 4:** Test passes; manual: record 2 prompts, check files play and are 16 kHz.
- [ ] **Step 5:** Commit `feat(research): team voice recording tool`.

### Task 2: Paper-model export (Kaggle)

**Files:**
- Create: `research/src/stage5_export.py`, `scripts/pull_model.sh`
- Output (committed except parity audio): `models/paper-v1/detector.npz`, `config.yaml`, `report.json`, `parity.npz`

**Interfaces:**
- Produces the model-directory format every later task reads:
  - `detector.npz`: `mu[2048]`, `sd[2048]`, `w[2048]`, `b[]` (float32) — logit = ((x−mu)/sd)·w + b.
  - `config.yaml`: `model_version, encoder, layer, tau, lam, theta_lo, theta_hi, prosody_mu[6], prosody_icov[6x6],
    delta, weights{ws,wv,wp,wc}, thresholds[3], beta, context{unknown_caller, request{none,info,otp,money},
    urgency_high}, speech_ratio_min: 0.30, win: 2.0, hop: 0.5`.
  - `report.json`: metrics the dashboard may display (`fleurs_test_eer`, `fleurs_test_fpr`, `librispeech_specificity`,
    plus demo-model gates from Task 13 when present).
  - `parity.npz`: `clip[n]` (paths relative to `data/`), `win_idx[n]`, `p[n]` for 20 test clips × up to 8 windows
    (1 s hop, research preprocessing).
- Consumes: Stage 2 outputs `vs-stage2-features-a`, `vs-stage2-features-b` (attached with `--after`).

- [ ] **Step 1:** `stage5_export.py MODE=paper`: reuse `stage4_experiments` code to fit the head on `xlsr_L6` with
  wd 1e-2, τ, λ (= 0.1), θ from dev-clean, prosody μ/Σ⁻¹ and δ = d95/ln 2 exactly as Stage 4; write the four files.
  Assert in-script that test EER is within 0.05 of 0.36 and τ within 0.02 of 0.794 (same data, same recipe).
- [ ] **Step 2:** Push and run: `python research/kaggle/kk.py code && python research/kaggle/kk.py push stage5_export
  --after vs-stage2-features-a --after vs-stage2-features-b`; poll `status`; `pull`; `scripts/pull_model.sh paper-v1`
  unpacks into `models/paper-v1/` and writes `models/ACTIVE` = `paper-v1`.
- [ ] **Step 3: Verify** `models/paper-v1/report.json` `fleurs_test_eer` ≈ 0.36; `python -c` loading `detector.npz`
  shows shapes (2048,).
- [ ] **Step 4:** Commit `feat(models): export paper model v1`.

### Task 3: Backend package, settings and model bundle

**Files:**
- Create: `backend/pyproject.toml` (package `vsguard`; deps sqlalchemy>=2, pyyaml, soundfile, python-multipart;
  dev: pytest, httpx), `backend/vsguard/__init__.py`, `backend/vsguard/settings.py`, `backend/vsguard/engine/__init__.py`,
  `backend/vsguard/engine/bundle.py`, `backend/tests/conftest.py`, `backend/tests/test_bundle.py`

**Interfaces:**
- Produces: `Settings(model_dir: Path, database_url: str, device: str, demo_audio: Path)`; `load_settings() -> Settings`
  (env `VSGUARD_MODEL` else `models/ACTIVE`; `VSGUARD_DB` default `sqlite:///backend/vsguard.db`; device `mps`/`cpu`).
- Produces: `@dataclass ModelBundle` with every `config.yaml` key plus `mu, sd, w, b`;
  `ModelBundle.load(path: Path) -> ModelBundle`; `ModelBundle.logit(x: np.ndarray[n,2048]) -> np.ndarray[n]`.
- Produces (conftest): fixture `tiny_bundle(tmp_path) -> Path` writing a valid bundle with random 2048-d weights.

- [ ] **Step 1: Failing tests:** `test_load_bundle` (keys loaded, `weights["ws"] == 0.45`, `thresholds == [25, 50, 75]`);
  `test_logit_matches_formula` (compare with `((x-mu)/sd)@w + b`); `test_missing_key_raises` (ValueError naming the key).
- [ ] **Step 2:** `.venv/bin/pip install -e "backend[dev]"`; `.venv/bin/pytest backend/tests -v` → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Tests pass.
- [ ] **Step 5:** Commit `feat(backend): settings and model bundle loader`.

### Task 4: Risk engine (pure functions)

**Files:**
- Create: `backend/vsguard/engine/risk.py`, `backend/tests/test_risk.py`

**Interfaces:**
- Produces: `Level = Literal["Low","Moderate","High","Critical"]`; `ACTIONS: dict[Level, str]` (Table I text);
  `@dataclass CallContext(known_caller: bool = True, request: Literal["none","info","otp","money"] = "none",
  urgency: Literal["low","high"] = "low")`; `calibrate(logit, tau) -> p`; `ema(q_prev: float | None, p, lam) -> float`;
  `r_spk(s_mean, theta_lo, theta_hi) -> float`; `mahalanobis(x[6], mu, icov) -> float`; `r_pro(d, delta) -> float`;
  `r_ctx(ctx, table: dict) -> float`; `risk_score(q, rspk: float | None, rpro, rctx, weights) -> float`;
  `level(R, thresholds, beta, rctx) -> Level`.

- [ ] **Step 1: Failing tests** with the spec's values:
  - `r_spk(0.562, .354, .562) == 0`, `r_spk(0.354, ...) == 1`, `r_spk(0.458, ...) == pytest.approx(0.5)`,
    clipped outside.
  - `r_pro(5.381 * ln 2, 5.381) == approx(0.5)`.
  - `r_ctx(CallContext(False, "money", "high")) == 1.0`; `(True, "info", "low") == 0.25`; `(True, "none", "low") == 0`.
  - `risk_score(.8, .5, .2, 1.0, W) == approx(68.0)`; with `rspk=None` → `approx(75.714, abs=1e-3)`.
  - `level(68.0, [25,50,75], 10, 1.0) == "Critical"` (thresholds 15/40/65); `level(64.9, ..., 1.0) == "High"`;
    `level(24.9, ..., 0.0) == "Low"`; `level(25.0, ..., 0.0) == "Moderate"`.
  - `ema(None, 0.9, 0.1) == 0.9`; `ema(0.9, 0.0, 0.1) == approx(0.81)`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Pass.
- [ ] **Step 5:** Commit `feat(backend): risk equations 1-7`.

### Task 5: Audio, feature extraction and Engine (real models)

**Files:**
- Create: `backend/vsguard/engine/audio.py`, `backend/vsguard/engine/features.py`, `backend/vsguard/engine/engine.py`,
  `backend/tests/test_audio.py`, `backend/tests/test_parity.py` (marked `slow`), `scripts/prefetch_models.py`

**Interfaces:**
- Produces (`audio.py`, copied from `research/src/common.py`/`extract.py` so the research code stays frozen):
  `SR = 16000`; `loudness_norm(y, -23.0)`; `denoise(y, strength=0.6)`; `speech_ratio(w) -> float` (Silero);
  `prepare_window(w) -> np.ndarray` (denoise → loudness_norm); `preprocess_clip(y) -> np.ndarray` (research
  `preprocess`); `load_audio(path_or_bytes) -> np.ndarray` (16 kHz mono float32, via soundfile + librosa resample).
- Produces (`features.py`): `class FeatureExtractor(encoder: str, layer: int, device: str)` with
  `ssl(w[n,32000]) -> [n,2048]` (model truncated to `layer` transformer layers, per-window z-normalised input),
  `ecapa(w) -> [n,192]` (L2-normalised), `prosody(w) -> [n,6]` (research `prosody_feats`).
- Produces (`engine.py`): `@dataclass WindowScores(p: np.ndarray, emb: np.ndarray, pros_d: np.ndarray)`;
  `class Engine(bundle, device)` with `score(windows) -> WindowScores`, `embed_utterance(y) -> np.ndarray[192]`
  (ECAPA on the preprocessed whole clip), `warmup() -> None`, `version: str`. Tests may substitute any object with the
  same three methods (`FakeEngine`, Task 6).

- [ ] **Step 1: Failing tests:** `test_loudness_norm_target` (RMS → −23 dBFS ±0.1); `test_speech_ratio_silence` (zeros
  → < 0.05); `test_load_audio_resamples` (44.1 kHz stereo WAV → 16 kHz mono, correct length); slow
  `test_parity_with_research`: for `models/paper-v1/parity.npz`, run `preprocess_clip` + 1 s-hop windows (first 8) +
  `Engine.score` → `max |Δp| < 0.05` and decisions (p ≥ .5) agree on ≥ 98% of windows.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement; `prefetch_models.py` downloads XLS-R and ECAPA into the HF/speechbrain caches
  (`models/cache/ecapa`).
- [ ] **Step 4:** `.venv/bin/pytest backend/tests -v -m "not slow"` pass; `.venv/bin/pytest backend/tests -m slow -v`
  pass (≈2 min on MPS, inference only).
- [ ] **Step 5: Verify latency:** `python -m vsguard.engine.engine --bench` prints mean per-window ms on MPS; expect
  ≈ 46 ms (measured earlier), must be < 200 ms.
- [ ] **Step 6:** Commit `feat(backend): streaming engine with XLS-R, ECAPA and prosody`.

### Task 6: Call session (streaming state)

**Files:**
- Create: `backend/vsguard/engine/session.py`, `backend/tests/fakes.py`, `backend/tests/test_session.py`

**Interfaces:**
- Consumes: Task 4 functions, Task 5 `Engine` interface.
- Produces: `@dataclass HopResult(t: float, speech: bool, p: float | None, q: float | None, S: float | None,
  r_spk: float | None, r_pro: float | None, r_ctx: float, R: float | None, level: Level | None, action: str | None)`;
  `class CallSession(engine, bundle, ref_embedding: np.ndarray | None, context: CallContext)` with
  `feed(pcm: np.ndarray) -> list[HopResult]` (float32 16 kHz, any chunk length), `set_context(ctx) -> None`,
  `summary() -> dict` (`peak_R, max_level, final_level, n_hops, first_alert_t`).
  `t` = end time of the window in seconds of call audio. Before the first speech window: `R`, `level`, `action` are
  `None`. After it, a silence window repeats the last q/S and recomputes R with the current context.
- Produces (`fakes.py`): `FakeEngine(p_seq: list[float], emb: np.ndarray, pros_d: float = 0.0)`.

- [ ] **Step 1: Failing tests:**
  - `test_first_hop_at_2s`: feeding 3.0 s in 0.1 s chunks yields hops at t = 2.0, 2.5, 3.0 exactly.
  - `test_silence_before_speech_has_no_level` (Review Focus 1): 3 s of zeros → all hops `speech False`, `level None`.
  - `test_silence_not_fed_to_ema`: speech p=0.9, silence, speech p=0.9 → q unchanged across the silence hop.
  - `test_running_speaker_mean`: S equals the cumulative mean of cosine similarities over speech hops.
  - `test_context_change_applies_next_hop`: switching to `(False, "money", "high")` lowers thresholds on the next hop.
  - `test_no_reference_renormalises`: `ref_embedding=None` → `r_spk None` and R uses `wv = 0` renormalised.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement (ring buffer of the last 2 s; process every 0.5 s of new audio).
  **Step 4:** Pass.
- [ ] **Step 5:** Commit `feat(backend): streaming call session`.

### Task 7: Database layer

**Files:**
- Create: `backend/vsguard/db.py`, `backend/tests/test_db.py`

**Interfaces:**
- Produces SQLAlchemy 2 models: `Speaker(id, name unique, embedding: bytes (float32[192]), consent: bool, created_at)`;
  `Call(id, started_at, ended_at, source: "mic"|"scenario", scenario_id, claimed_speaker_id FK nullable on delete set
  null, context JSON, peak_R, max_level, final_level, first_alert_t, model_version)`; `WindowScore(id, call_id FK,
  t, speech, p, q, S, r_spk, r_pro, r_ctx, R, level)`; `Incident(id, call_id FK, t, level, R, action, created_at)`.
  `make_engine_and_session(url) -> sessionmaker`; `init_db(url)` creates tables. No column stores audio.
- [ ] **Step 1: Failing tests:** round-trip a speaker embedding (bytes ↔ float32 array equal); deleting a speaker sets
  `claimed_speaker_id` to null; `test_no_audio_columns` (no `LargeBinary` column except `Speaker.embedding`, size
  check 768 bytes).
- [ ] **Step 2–4:** Run → FAIL; implement; pass.
- [ ] **Step 5:** Commit `feat(backend): persistence models`.

### Task 8: API (REST + WebSocket)

**Files:**
- Create: `backend/vsguard/main.py`, `backend/vsguard/api/speakers.py`, `backend/vsguard/api/calls.py`,
  `backend/vsguard/api/ws.py`, `backend/vsguard/scenarios.py`, `backend/tests/test_api.py`

**Interfaces:**
- Produces: `create_app(settings, engine=None) -> FastAPI` (builds the real `Engine` and calls `warmup()` on startup
  unless one is injected); CORS for `http://localhost:3000`.
- REST: `GET /api/health` → `{status, model_version, device, report}`; `GET /api/speakers`; `POST /api/speakers`
  (multipart: `name`, `consent=true`, exactly 3 `files`) → 201 `{id, name}`; `DELETE /api/speakers/{id}`;
  `GET /api/calls`; `GET /api/calls/{id}` (with windows); `GET /api/incidents`; `GET /api/scenarios`.
- WS `/ws/call`: client → `{"type":"start","source":"mic"|"scenario","scenario_id"?,"claimed_speaker_id"?,
  "context":{known_caller,request,urgency}}`, then binary Int16 LE 16 kHz frames (mic only), `{"type":"context",...}`,
  `{"type":"stop"}`. Server → `{"type":"started","call_id"}`, per hop `{"type":"hop", ...HopResult}`, at end
  `{"type":"summary", ...}`. For `source: "scenario"` the server reads the file and feeds it in 0.1 s chunks at
  real-time pace. Inference runs in a thread (`run_in_executor`). Every hop is stored; an `Incident` is created when a
  hop's level is High or Critical and is higher than the call's previous max level.
- Consumes: `scenarios.py`: `load_scenarios(path: Path) -> list[Scenario]` from `demo_audio/scenarios.yaml`
  (Task 9 format).

- [ ] **Step 1: Failing tests** (TestClient, `FakeEngine`, tmp SQLite):
  - `test_enrol_and_list`; `test_enrol_requires_three_clips` and `test_enrol_rejects_short_clip` (< 1 s speech) → 422
    with a message (Review Focus 4); `test_enrol_requires_consent` → 422.
  - `test_ws_mic_call_stores_hops_and_incident`: FakeEngine p = [0.95]*10, 5 s of audio → ≥ 7 hop messages, call row
    with `max_level` "Critical", one incident.
  - `test_ws_disconnect_saves_call` (Review Focus 3): close the socket after 3 s of audio without `stop` → call has
    `ended_at` and `final_level`.
  - `test_health_reports_version`.
- [ ] **Step 2–4:** Run → FAIL; implement; pass.
- [ ] **Step 5: Verify** with the real engine: `.venv/bin/uvicorn vsguard.main:app --port 8000`, then
  `python scripts/ws_smoke.py data/real/libri/<some>.flac` prints hops and per-hop server processing ms (< 500).
- [ ] **Step 6:** Commit `feat(backend): REST and streaming WebSocket API`.

### Task 9: Demo scenarios

**Files:**
- Create: `scripts/build_scenarios.py`, `backend/tests/test_scenarios.py`
- Output (gitignored): `demo_audio/*.wav`, `demo_audio/scenarios.yaml`

**Interfaces:**
- `scenarios.yaml` entries: `id, title, description, files[] (concatenated), claimed_speaker (name or null),
  context{...}, expect: Low|Moderate|High|Critical (max level), enrol_files[] (optional, for the claimed speaker)`.
- Initial set from local `data/` (LibriSpeech speaker S, enrolment from utterances 0–2):
  `genuine-enrolled` (S, info, low → expect ≤ Moderate), `genuine-urgent-money` (S, money, high → expect High:
  verification prompt), `clone-urgent-money` (XTTS clone of S, money, high → Critical), `unknown-tts-otp` (edge-tts
  unseen voice, otp, high → Critical), `hindi-genuine`, `marathi-synthetic`. Team scenarios added in Task 13.
- [ ] **Step 1: Failing test:** `test_load_scenarios` parses a sample yaml; missing file → clear error.
- [ ] **Step 2–4:** FAIL; implement builder (copies + concatenates audio, enrols speakers through the API or DB);
  pass.
- [ ] **Step 5: Verify:** `python scripts/build_scenarios.py` then `python scripts/rehearse.py --scenarios-only`
  (Task 12) lists each scenario's max level. Pick speaker S by running candidates through the engine and choosing one
  whose genuine calls stay ≤ Moderate with the current model; record the choice in the yaml comment.
- [ ] **Step 6:** Commit `feat: demo scenario builder`.

### Task 10: Dashboard — live call page

**Files:**
- Create: `frontend/` (`npx create-next-app@latest frontend --ts --app --eslint --no-tailwind --src-dir`),
  `frontend/src/lib/audio/downsample.ts`, `frontend/public/pcm-worklet.js`, `frontend/src/lib/callState.ts`,
  `frontend/src/lib/api.ts`, `frontend/src/app/page.tsx` (Live call), components `RiskGauge.tsx`, `Timeline.tsx`
  (Recharts), `EvidenceBars.tsx`, `ContextControls.tsx`, `SourcePicker.tsx`, tests `frontend/src/lib/*.test.ts`

**Interfaces:**
- Consumes: Task 8 REST/WS protocol (`NEXT_PUBLIC_API=http://localhost:8000`).
- Produces: `downsampleTo16k(input: Float32Array, inputRate: number) -> Int16Array`;
  `callReducer(state: CallState, action: CallAction) -> CallState` with actions `started`, `hop`, `summary`,
  `mic_error`, `ws_closed`, `reset`.

- [ ] **Step 1: Failing Vitest tests:**
  - `downsample 48k`: a 1 kHz sine of 4800 samples at 48 kHz → 1600 samples; dominant frequency still 1 kHz; values
    clipped to Int16 (Review Focus 2). Same for 44.1 kHz → `round(n·16000/44100)` samples.
  - `callReducer`: `hop` appends to `history` and sets `current`; `mic_error` sets `error` and `status: "idle"` without
    clearing history (Review Focus 5); `hop` with `level: null` shows "Listening…".
- [ ] **Step 2–4:** `npm test` FAIL; implement; pass.
- [ ] **Step 5:** Build the page per spec §5.5: gauge 0–100 coloured by level with the Table I action text; timeline
  of R and 100·q with the context-lowered threshold lines; four evidence bars (100·q, 100·r_spk, 100·r_pro, 100·r_ctx);
  "speech detected" dot; source picker (Microphone / scenarios from `/api/scenarios`); claimed caller dropdown
  (`/api/speakers` + "Unknown"); context controls sending `context` messages mid-call; footer with `model_version`.
- [ ] **Step 6: Verify manually** with backend running: a scenario call renders; mic call renders; denying mic
  permission shows the error banner.
- [ ] **Step 7:** Commit `feat(frontend): live call dashboard`.

### Task 11: Dashboard — enrolment and history

**Files:**
- Create: `frontend/src/app/enrol/page.tsx`, `frontend/src/app/history/page.tsx`,
  `frontend/src/app/history/[id]/page.tsx`, `frontend/src/lib/wav.ts`, `frontend/src/lib/wav.test.ts`

**Interfaces:**
- Produces: `encodeWav(pcm: Int16Array, rate = 16000) -> Blob` (used by enrolment recording, reusing the worklet).
- [ ] **Step 1: Failing test:** `encodeWav` header: "RIFF", "WAVE", sample rate 16000, data size = 2·n.
- [ ] **Step 2–4:** FAIL; implement; pass.
- [ ] **Step 5:** Enrol page: name, consent checkbox (required), record or upload 3 clips with playback, submit →
  shows server errors verbatim; list + delete enrolled speakers. History: table of calls (time, source, claimed caller,
  peak R, max level); detail page with the stored timeline and incidents.
- [ ] **Step 6: Verify manually:** enrol yourself with 3 clips; a mic call claiming that speaker shows S rising toward
  your similarity; the call appears in history.
- [ ] **Step 7:** Commit `feat(frontend): enrolment and call history`.

### Task 12: Run script, rehearsal and README

**Files:**
- Create: `scripts/run_demo.sh`, `scripts/rehearse.py`, `scripts/ws_smoke.py` (if not done in Task 8), `README.md`

- [ ] **Step 1:** `run_demo.sh`: checks `models/ACTIVE`, runs `prefetch_models.py --offline-check`, starts
  `uvicorn vsguard.main:app --port 8000` and `npm run start` (after `npm run build`), opens `http://localhost:3000`,
  stops both on Ctrl-C.
- [ ] **Step 2:** `rehearse.py`: streams every scenario through the running server over WS and checks `expect`; with
  `--team recordings/` also streams each member's held-out `demo` clips (claiming that member) and asserts no
  High/Critical; prints p50/p95 per-hop server processing time and asserts p95 < 500 ms. Exit code ≠ 0 on any failure.
- [ ] **Step 3: Verify:** `scripts/run_demo.sh` starts everything with the network off (Wi-Fi disabled) after one
  online prefetch; `python scripts/rehearse.py` passes on the current model or lists the failing scenarios.
- [ ] **Step 4:** README: setup (venv, `pip install -e backend[dev]`, `npm ci`), prefetch, run, the demo script
  (order: genuine teammate → urgent money from genuine → clone → unknown TTS → examiner speaks live; what to say at
  each step), troubleshooting (mic permission, port in use, MPS fallback), privacy notes, how to swap models.
- [ ] **Step 5:** Commit `feat: demo run script, rehearsal checks and README`.

### Task 13: Demo model with LibriSpeech and team voices (Kaggle) — after recordings exist

**Files:**
- Modify: `research/src/stage5_export.py` (MODE=demo), `scripts/build_scenarios.py` (team scenarios)
- Output: `models/demo-v1/` (same format as Task 2)

- [ ] **Step 1:** Upload `recordings/` as private Kaggle dataset `<user>/vs-team-recordings` (training + demo splits
  from `split.json`; enrol/demo clips never used for training).
- [ ] **Step 2:** MODE=demo: add LibriSpeech train-clean-100 genuine (40 speakers × 20 utterances, disjoint from
  test-clean/dev-clean speakers) and XTTS-v2 clones of those 40 speakers (`--xtts`), plus team `train` clips; extract
  XLS-R L6 + prosody (clean + augmented, as Stage 2); retrain head; refit τ; keep λ = 0.1; recompute θ, prosody stats.
- [ ] **Step 3:** Gates written to `report.json` (stop and report to the user if any fails, do not swap):
  FLEURS test EER ≤ 0.60% and FPR ≤ 3.0%; LibriSpeech test-clean genuine window specificity ≥ 95% (paper model
  73.84%); team held-out window false-alarm rate ≤ 2%; LibriSpeech clone window recall ≥ 98%.
- [ ] **Step 4:** Pull to `models/demo-v1/`; run `python scripts/rehearse.py --team recordings/` with
  `VSGUARD_MODEL=models/demo-v1`; if it passes, set `models/ACTIVE` = `demo-v1` and add team-genuine scenarios.
- [ ] **Step 5:** Commit `feat(models): demo model v1 with LibriSpeech and team voices`.
