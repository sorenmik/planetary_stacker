"""New versions: comparing versions, reading GitHub's answer, and when it is asked. (No test here uses the network.)"""
from __future__ import annotations

import io
import json
import urllib.error
from types import SimpleNamespace

import pytest

from planetary_stacker import __version__, update

URL = "https://github.com/x/y/releases/tag/"


def test_versions():
    assert update.parse_version(__version__) is not None
    assert update.is_newer("99.0.0") and not update.is_newer(__version__) and not update.is_newer("nonsense")
    assert update.is_newer("0.2.0-beta.10", "0.2.0-beta.9") and update.is_newer("0.2.0", "0.2.0-rc1")
    assert update.version_text("0.1.0") == "0.1.0 beta" and update.version_text("1.0.0") == "1.0.0"
    assert update.is_beta("1.1.0-rc1") and not update.is_beta("1.1.0")


@pytest.fixture
def github(monkeypatch):
    """GitHub's answer to the next request."""
    def answer(payload=None, status=200):
        def fake_urlopen(req, timeout):
            assert req.full_url == "https://api.github.com/repos/sorenmik/planetary_stacker/releases?per_page=20"
            assert {k.lower() for k in req.headers} == {"accept", "user-agent"}  # nothing about the user
            # (an older imager, whose check this is, always gives its own name)
            assert req.get_header("User-agent") == ("planetary-stacker" if hasattr(update.imager, "USER_AGENT")
                                                    else "planetary-imager")
            if status != 200:
                raise urllib.error.HTTPError(req.full_url, status, "status", {}, None)
            return io.BytesIO(json.dumps(payload).encode())

        monkeypatch.setattr(update.imager.urllib.request, "urlopen", fake_urlopen)
    return answer


def test_latest_release_from_github(github):
    one = {"tag_name": "v0.3.1", "html_url": URL + "v0.3.1", "draft": False, "prerelease": False}
    rc = {"tag_name": "v1.4.0-rc1", "html_url": URL + "v1.4.0-rc1", "prerelease": True}
    github([rc, one])
    assert update.latest_release(running="0.3.0") == update.Release("1.4.0-rc1", URL + "v1.4.0-rc1")
    assert update.latest_release(running="0.9.0").version == "1.4.0-rc1"
    assert update.latest_release(running="1.3.0").version == "0.3.1"  # a finished version is not offered betas
    github([])
    assert update.latest_release() is None  # nothing released yet
    github(status=403)
    with pytest.raises(OSError):  # rate limited: an error, not "no release"
        update.latest_release()


def test_asked_at_most_once_a_day_and_only_when_wanted():
    s = SimpleNamespace(check_updates=True, update_checked_at=0.0, update_latest="", update_latest_url="", update_skip="")
    now = 1_800_000_000.0
    assert update.due(s, now) and update.news(s) is None
    update.remember(s, update.Release("99.0.0", URL + "v99.0.0"), now)
    assert not update.due(s, now + 23 * 3600) and update.due(s, now + 25 * 3600)
    assert update.due(s, now - 3600)  # the clock was put back
    assert update.news(s) == update.Release("99.0.0", URL + "v99.0.0")  # known without asking again
    s.update_skip = "99.0.0"
    assert update.news(s) is None
    s.update_skip, s.check_updates = "", False
    assert update.news(s) is None and not update.due(s, now + 25 * 3600)
    s.check_updates = True
    update.remember(s, None, now)
    assert update.news(s) is None and not update.due(s, now + 1)
