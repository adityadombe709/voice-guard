from pathlib import Path

from vsguard.settings import load_settings


def test_settings_from_active_file(tmp_path, monkeypatch):
    (tmp_path / "models" / "paper-v1").mkdir(parents=True)
    (tmp_path / "models" / "ACTIVE").write_text("paper-v1\n")
    monkeypatch.delenv("VSGUARD_MODEL", raising=False)
    s = load_settings(root=tmp_path)
    assert s.model_dir == tmp_path / "models" / "paper-v1"
    assert s.database_url == f"sqlite:///{tmp_path / 'backend' / 'vsguard.db'}"


def test_settings_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("VSGUARD_MODEL", str(tmp_path / "m"))
    monkeypatch.setenv("VSGUARD_DB", "sqlite:///x.db")
    s = load_settings(root=tmp_path)
    assert s.model_dir == Path(tmp_path / "m") and s.database_url == "sqlite:///x.db"
