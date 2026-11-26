"""Tests for model metadata and bundled assets."""

from __future__ import annotations

from personal_assistant.models import (
    MODEL_SPECS,
    bundled_wakeword_path,
    model_status,
)


def test_model_specs_are_complete() -> None:
    for spec in MODEL_SPECS:
        assert spec.filename
        assert spec.url.startswith("https://")
        assert len(spec.sha256) == 64
        assert spec.size > 0


def test_wakeword_is_bundled() -> None:
    path = bundled_wakeword_path()
    assert path.is_file()
    assert path.name == "miku.onnx"


def test_model_status_reports_missing_files(tmp_path) -> None:
    status = model_status(tmp_path)
    missing = [name for name, _path, ok in status if not ok]
    assert set(missing) == {spec.filename for spec in MODEL_SPECS}
