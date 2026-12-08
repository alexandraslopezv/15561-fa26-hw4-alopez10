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


def main() -> int:
    if (DATA_DIR / "train" / "pos").is_dir():
        print(f"Dataset already present at {DATA_DIR}")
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
