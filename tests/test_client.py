import os
from datetime import UTC, datetime

import pytest

from cfb_sim.data import client as client_module
from cfb_sim.data.client import CFBDClient, CFBDError


class FakeResponse:
    def __init__(self, status, data=None):
        self.status_code, self.ok, self._data = status, status < 400, data

    def json(self):
        return self._data


@pytest.fixture
def api(monkeypatch):
    """Queue of fake responses, plus a log of the calls made."""
    queue, calls = [], []

    def get(url, **kwargs):
        calls.append((url, kwargs))
        return queue.pop(0)

    monkeypatch.setattr(client_module.requests, "get", get)
    monkeypatch.setattr(client_module.time, "sleep", lambda _: None)
    return queue, calls


def test_second_fetch_uses_cache_and_refresh_does_not(api, tmp_path):
    queue, calls = api
    queue += [FakeResponse(200, [1]), FakeResponse(200, [2])]
    client = CFBDClient("key", tmp_path)
    assert client.fetch("games", 2024, "/games", {}) == [1]
    assert client.fetch("games", 2024, "/games", {}) == [1]
    assert len(calls) == 1
    assert client.fetch("games", 2024, "/games", {}, refresh=True) == [2]
    assert calls[0][1]["headers"] == {"Authorization": "Bearer key"}


def test_temporary_errors_are_retried(api, tmp_path):
    queue, calls = api
    queue += [FakeResponse(503), FakeResponse(429), FakeResponse(200, [])]
    assert CFBDClient("key", tmp_path).fetch("games", 2024, "/games", {}) == []
    assert len(calls) == 3


@pytest.mark.parametrize("status", [400, 401, 404])
def test_permanent_errors_fail_at_once_and_are_not_cached(api, tmp_path, status):
    queue, calls = api
    queue.append(FakeResponse(status))
    with pytest.raises(CFBDError, match=str(status)):
        CFBDClient("key", tmp_path).fetch("games", 2024, "/games", {})
    assert len(calls) == 1
    assert not list(tmp_path.rglob("*.json"))


def test_missing_key_is_explained(monkeypatch, tmp_path):
    monkeypatch.setattr(client_module, "load_dotenv", lambda _: None)
    monkeypatch.delenv("CFBD_API_KEY", raising=False)
    with pytest.raises(CFBDError, match="CFBD_API_KEY is not set"):
        CFBDClient(raw_dir=tmp_path).fetch("games", 2024, "/games", {})


def test_file_saved_before_the_season_ended_is_downloaded_again(api, tmp_path):
    queue, calls = api
    queue += [FakeResponse(200, ["partial"]), FakeResponse(200, ["complete"])]
    client = CFBDClient("key", tmp_path)
    client.fetch("games", 2026, "/games", {})
    end = datetime(2027, 2, 1, tzinfo=UTC)
    saved = tmp_path / "2026" / "games.json"
    os.utime(saved, (end.timestamp() - 1, end.timestamp() - 1))
    assert client.fetch("games", 2026, "/games", {}, newer_than=end) == ["complete"]
    os.utime(saved, (end.timestamp() + 1, end.timestamp() + 1))
    assert client.fetch("games", 2026, "/games", {}, newer_than=end) == ["complete"]
    assert len(calls) == 2
