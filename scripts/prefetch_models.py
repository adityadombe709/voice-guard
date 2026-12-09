"""Download (or, with --offline-check, verify) every model the live system needs, so the demo runs without internet.

usage: python scripts/prefetch_models.py [--offline-check]
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ECAPA_DIR = ROOT / "models" / "cache" / "ecapa"


def main() -> int:
    offline = "--offline-check" in sys.argv
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(ROOT / "backend"))
    from vsguard.engine.bundle import ModelBundle
    from vsguard.engine.engine import Engine
    from vsguard.settings import load_settings

    s = load_settings()
    try:
        e = Engine(ModelBundle.load(s.model_dir), "cpu", ecapa_dir=str(ECAPA_DIR))
        e.warmup()
        from silero_vad import load_silero_vad
        load_silero_vad()
    except Exception as ex:  # noqa: BLE001
        print(f"MODELS NOT READY{' (offline)' if offline else ''}: {ex!r}")
        return 1
    print(f"models ready: {e.version} ({s.model_dir.name}), XLS-R layer {e.bundle.layer}, ECAPA, Silero VAD")
    return 0


if __name__ == "__main__":
    sys.exit(main())
