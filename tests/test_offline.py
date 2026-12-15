import pytest

from proteinatlas import data


def test_data_unavailable_when_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9/")
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:9/")
    with pytest.raises(data.DataUnavailable):
        data._get("https://example.invalid/x.csv", tmp_path / "x.csv", timeout=3)
