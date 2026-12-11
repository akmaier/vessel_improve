"""Code version of a run, read once at import time (i.e. when the run starts), recorded in every result JSON."""
import os
import subprocess

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _git(*args):
    try:
        return subprocess.run(["git", "-C", _REPO, *args], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


CODE_VERSION = (_git("rev-parse", "--short=12", "HEAD") or "unknown") + \
    ("+dirty" if _git("status", "--porcelain", "--untracked-files=no", "--", "vessel", "scripts") else "")
