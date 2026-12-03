"""Download the Cricsheet IPL ball-by-ball data (CSV2 format) into dataset/raw/.

    python src/get_data.py
Source: https://cricsheet.org/downloads/ipl_male_csv2.zip  (free open data, attribution required)
"""
import urllib.request
from pathlib import Path

URL = "https://cricsheet.org/downloads/ipl_male_csv2.zip"
OUT = Path(__file__).resolve().parent.parent / "dataset" / "raw" / "ipl_male_csv2.zip"

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists() and OUT.stat().st_size > 5_000_000:
        print("already downloaded:", OUT)
    else:
        print("downloading", URL)
        urllib.request.urlretrieve(URL, OUT)
        print("saved", OUT, OUT.stat().st_size, "bytes")
