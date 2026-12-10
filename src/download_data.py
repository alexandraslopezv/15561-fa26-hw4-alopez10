"""Download and unpack the IMDB dataset into ./data (one-time, ~84 MB).

Kept out of git: see .gitignore. Run:  python src/download_data.py
"""
from __future__ import annotations

import sys
import tarfile
import urllib.request
from pathlib import Path

from config import DATA_DIR, PROJECT_ROOT

URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
ARCHIVE = PROJECT_ROOT / "data" / "aclImdb_v1.tar.gz"

# Out-of-domain test set used by src/generalization_analysis.py:
# Pang & Lee (2005), 5,331 positive / 5,331 negative Rotten Tomatoes sentences.
RT_URL = ("https://www.cs.cornell.edu/people/pabo/movie-review-data/"
          "rt-polaritydata.tar.gz")
RT_ARCHIVE = PROJECT_ROOT / "data" / "rt" / "rt-polaritydata.tar.gz"
RT_DIR = PROJECT_ROOT / "data" / "rt" / "rt-polaritydata"


def fetch_rotten_tomatoes() -> None:
    """Out-of-domain test set (~0.5 MB) for the generalisation analysis."""
    if RT_DIR.is_dir():
        print(f"Rotten Tomatoes data already present at {RT_DIR}")
        return
    RT_ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if not RT_ARCHIVE.exists():
        print(f"Downloading {RT_URL} ...")
        urllib.request.urlretrieve(RT_URL, RT_ARCHIVE)
    with tarfile.open(RT_ARCHIVE) as tf:
        members = [m for m in tf.getmembers()
                   if not (m.name.startswith("/") or ".." in Path(m.name).parts)]
        tf.extractall(RT_ARCHIVE.parent, members=members)
    print(f"Done: {RT_DIR}")


def main() -> int:
    if (DATA_DIR / "train" / "pos").is_dir():
        print(f"Dataset already present at {DATA_DIR}")
        fetch_rotten_tomatoes()
        return 0
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        print(f"Downloading {URL} ...")
        urllib.request.urlretrieve(URL, ARCHIVE)
    print("Extracting ...")
    with tarfile.open(ARCHIVE) as tf:
        members = [m for m in tf.getmembers()
                   if not (m.name.startswith("/") or ".." in Path(m.name).parts)]
        tf.extractall(ARCHIVE.parent, members=members)
    print(f"Done: {DATA_DIR}")
    fetch_rotten_tomatoes()
    return 0


if __name__ == "__main__":
    sys.exit(main())
