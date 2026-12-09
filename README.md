# Real-Time Voice Cloning Fraud Detection

B.E. project (MMCOE, Pune): real-time detection of voice-cloning impersonation through multi-signal risk fusion —
synthetic-speech detection, speaker verification, prosody and call context fused into a 0–100 risk score.

| Folder | Contents |
|---|---|
| `research/src` | Data preparation, speech synthesis, feature extraction and experiments behind the paper |
| `research/kaggle` | Tooling that runs the heavy stages on Kaggle GPUs |
| `results/` | Measured results and figures used in the paper |
| `paper/` | Builder for the revised paper (`build_paper.py`) |
| `models/` | Exported models used by the live system |
| `docs/` | Design and implementation plans |

The live demo system (FastAPI backend + Next.js dashboard) is under construction; see
`docs/superpowers/plans/2026-12-09-live-demo-system.md`.
