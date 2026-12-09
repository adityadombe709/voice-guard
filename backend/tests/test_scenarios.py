import pytest
import soundfile as sf
import yaml

from fakes import speech
from vsguard.scenarios import load_scenarios, scenario_audio


def write(tmp_path, entries):
    (tmp_path / "scenarios.yaml").write_text(yaml.safe_dump({"scenarios": entries}))
    return tmp_path / "scenarios.yaml"


def entry(**kw):
    e = {"id": "s1", "title": "T", "description": "D", "files": ["a.wav", "b.wav"], "claimed_speaker": "Spk",
         "context": {"known_caller": True, "request": "info", "urgency": "low"}, "expect": "Moderate",
         "label": "genuine", "enrol_files": ["e1.wav", "e2.wav", "e3.wav"]}
    return e | kw


def test_load_scenarios_parses_and_concatenates(tmp_path):
    for n in ("a", "b", "e1", "e2", "e3"):
        sf.write(tmp_path / f"{n}.wav", speech(1.0), 16000)
    [s] = load_scenarios(write(tmp_path, [entry()]))
    assert s.id == "s1" and s.label == "genuine" and s.expect == "Moderate" and len(s.enrol_files) == 3
    assert len(scenario_audio(s, tmp_path)) == 16000 * 2 + int(0.4 * 16000)


def test_missing_audio_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="a.wav"):
        load_scenarios(write(tmp_path, [entry(enrol_files=[])]))


def test_missing_yaml_means_no_scenarios(tmp_path):
    assert load_scenarios(tmp_path / "nope.yaml") == []


def test_bad_label_rejected(tmp_path):
    for n in ("a", "b", "e1", "e2", "e3"):
        sf.write(tmp_path / f"{n}.wav", speech(1.0), 16000)
    with pytest.raises(ValueError, match="label"):
        load_scenarios(write(tmp_path, [entry(label="maybe")]))
