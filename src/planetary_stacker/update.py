"""Is a newer version out? Asks GitHub for the project's releases, as Planetary Imager does (and with its code).

One HTTPS request to GitHub's public API, no account. Nothing about the user or the computer is sent
beyond what every web request carries (GitHub sees the IP address, as with any visit to github.com).
The window asks at most once a day, and only while that is switched on; offline it simply finds nothing.

What is remembered between two starts are five of the window's settings (gui/settings.py):

    check_updates: bool = True        the switch
    update_checked_at: float = 0.0    when GitHub was asked last (UTC seconds)
    update_latest: str = ""           the newest version it told, and
    update_latest_url: str = ""       its page
    update_skip: str = ""             the version the user does not want to hear of again
"""
from __future__ import annotations

import time

from planetary_imager import update as imager
from planetary_imager.update import CHECK_EVERY_S, Release, parse_version

from . import __version__

__all__ = ["CHECK_EVERY_S", "RELEASES_PAGE", "REPO", "Release", "due", "is_beta", "is_newer", "latest_release", "news",
           "parse_version", "remember", "version_text"]

REPO = "sorenmik/planetary_stacker"
RELEASES_URL = f"https://api.github.com/repos/{REPO}/releases?per_page=20"  # (newest first, no drafts)
RELEASES_PAGE = f"https://github.com/{REPO}/releases"
USER_AGENT = "planetary-stacker"  # what the program calls itself: GitHub wants a name with every request


def is_beta(version: str = __version__) -> bool:
    """Everything before 1.0.0 is a beta, and so is a pre-release (1.2.0-beta.1)."""
    return imager.is_beta(version)


def version_text(version: str = __version__) -> str:
    """The version as people read it: "0.1.0 beta" ("0.2.0-rc1" already says what it is)."""
    return imager.version_text(version)


def is_newer(version: str, than: str = __version__) -> bool:
    """True when `version` is a later version than `than` (False if either is not a version)."""
    return imager.is_newer(version, than)


def latest_release(timeout: float = 5.0, running: str = __version__) -> Release | None:
    """The newest published release, or None if GitHub has none. It waits for the network: not on the window's thread.
    A pre-release counts only while `running` is a beta itself. Raises OSError / ValueError when GitHub cannot be reached or
    answers nonsense: at the daily check that is only logged, after "Check now" it is told."""
    # (an imager from before it took a name has no USER_AGENT: then it calls itself planetary-imager)
    name = {"user_agent": USER_AGENT} if hasattr(imager, "USER_AGENT") else {}
    return imager.latest_release(timeout, RELEASES_URL, running, **name)


# ------------------------------------------------------------------ with the window's settings
def due(settings, now: float | None = None) -> bool:
    """Is it time to ask GitHub? (Switched on, and not asked in the last 24 hours. A clock that was put back does not stop
    it.)"""
    now = time.time() if now is None else now
    return bool(settings.check_updates) and not 0 <= now - settings.update_checked_at < CHECK_EVERY_S


def remember(settings, release: Release | None, now: float | None = None) -> None:
    """GitHub has answered: keep it in the settings (whoever calls saves them)."""
    settings.update_checked_at = time.time() if now is None else now
    settings.update_latest = release.version if release is not None else ""
    settings.update_latest_url = release.url if release is not None else ""


def news(settings) -> Release | None:
    """The newer version to tell the user about, from what is remembered: None when there is none, it is to be skipped, or
    the check is switched off."""
    version = settings.update_latest
    if not settings.check_updates or not is_newer(version) or version == settings.update_skip:
        return None
    return Release(version, settings.update_latest_url or RELEASES_PAGE)
