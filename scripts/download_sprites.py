"""
Robust downloader with delay and retries for Overcooked-AI sprite assets.
"""

import time
import urllib.request
from pathlib import Path

TARGET_DIR = Path(__file__).resolve().parent.parent / "web" / "static" / "sprites"
TARGET_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://raw.githubusercontent.com/HumanCompatibleAI/overcooked-demo/master/server/static/assets/"

FILES = [
    "objects.json",
    "terrain.png",
    "terrain.json",
    "soups.png",
    "soups.json",
    "tiles.png",
    "tiles.json"
]

def download_remaining():
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
    }

    for fname in FILES:
        dest = TARGET_DIR / fname
        if dest.exists() and dest.stat().st_size > 0:
            print(f" -> Skipping {fname} (already downloaded)")
            continue

        url = BASE_URL + fname
        print(f" -> Fetching {fname}...")
        downloaded = False

        for attempt in range(1, 4):
            try:
                time.sleep(1.0)
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=15) as resp, open(dest, "wb") as f:
                    f.write(resp.read())
                print(f"    ✓ Saved {fname} ({dest.stat().st_size:,} bytes)")
                downloaded = True
                break
            except Exception as e:
                print(f"    Attempt {attempt} failed for {fname}: {e}")
                time.sleep(2.0)

        if not downloaded:
            print(f"    ✗ Could not download {fname}")

if __name__ == "__main__":
    download_remaining()
