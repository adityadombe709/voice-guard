"""Stage 6: pack the audio the live demo needs (synthetic test clips + LibriSpeech XTTS clones) into
RES/demo_audio_pack.tar, so the laptop can download it without the whole corpus."""
import tarfile
from pathlib import Path

from common import IN_ROOTS, RES


def main():
    out = RES / "demo_audio_pack.tar"
    n = 0
    with tarfile.open(out, "w") as tf:
        for root in IN_ROOTS:
            for sub in ("fake/test", "fake/libri"):
                d = Path(root) / sub
                if d.is_dir():
                    for f in sorted(d.iterdir()):
                        tf.add(f, arcname=f"data/{sub}/{f.name}")
                        n += 1
            for m in ("fake/manifest_test.csv", "fake/manifest_libri.csv"):
                if (Path(root) / m).exists():
                    tf.add(Path(root) / m, arcname=f"data/{m}")
    print(f"packed {n} files, {out.stat().st_size / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
