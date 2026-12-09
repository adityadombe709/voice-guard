import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from record import split_recordings  # noqa: E402


def files(n):
    return [Path(f"rec/{i:02d}.wav") for i in range(n)]


def test_split_recordings_sizes_and_disjoint():
    s = split_recordings(files(30))
    assert len(s["train"]) == 18 and len(s["enrol"]) == 3 and len(s["demo"]) == 9
    all_ = s["train"] + s["enrol"] + s["demo"]
    assert len(set(all_)) == 30


def test_split_recordings_deterministic():
    assert split_recordings(files(30), seed=7) == split_recordings(files(30), seed=7)
    assert split_recordings(files(30), seed=7) != split_recordings(files(30), seed=8)


def test_split_recordings_too_few_raises():
    import pytest
    with pytest.raises(ValueError):
        split_recordings(files(5))
