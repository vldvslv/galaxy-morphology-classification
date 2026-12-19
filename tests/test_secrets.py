"""The Groq API key must never be stored in the repository."""

import re
import subprocess

import pytest

from src.config import REPO_ROOT

# Groq keys start with "gsk_" followed by a long random string.
KEY_PATTERN = re.compile(rb"gsk_[A-Za-z0-9]{20,}")


def repository_files():
    """Files git would commit: tracked ones plus untracked ones that are not ignored."""
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                             cwd=REPO_ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git is not available")
    return [REPO_ROOT / name for name in out.decode().split("\0") if name]


def test_no_api_key_in_repository_files():
    files = repository_files()
    assert files, "no files found"
    leaks = [str(path.relative_to(REPO_ROOT)) for path in files
             if path.is_file() and KEY_PATTERN.search(path.read_bytes())]
    assert leaks == []


def test_local_secrets_file_is_ignored_by_git():
    result = subprocess.run(["git", "check-ignore", "-q", ".streamlit/secrets.toml"], cwd=REPO_ROOT)
    assert result.returncode == 0


def test_app_reads_the_key_through_get_secret():
    source = (REPO_ROOT / "app" / "app.py").read_text(encoding="utf-8")
    assert 'get_secret("GROQ_API_KEY")' in source
    assert not KEY_PATTERN.search(source.encode())
