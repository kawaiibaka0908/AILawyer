"""
Legal Document Downloader for AI Lawyer.
Fetches public domain legislative acts and statutes into data/raw/.
"""

import os
import urllib.request
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

OFFICIAL_SOURCES = {
    "consumer_protection_act_2019.pdf": "https://consumeraffairs.nic.in/sites/default/files/CP%20Act%202019.pdf",
    "model_tenancy_act_2021.pdf": "https://mohua.gov.in/pdf/60be0c3b060d4Model_Tenancy_Act_English.pdf"
}

def download_statutes(output_dir: str = None) -> dict:
    base_dir = Path(__file__).resolve().parent.parent.parent.parent
    target_dir = Path(output_dir) if output_dir else base_dir / "data" / "raw"
    target_dir.mkdir(parents=True, exist_ok=True)
    
    status = {}
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    for filename, url in OFFICIAL_SOURCES.items():
        filepath = target_dir / filename
        if filepath.exists() and filepath.stat().st_size > 1000:
            status[filename] = f"Already exists ({filepath.stat().st_size // 1024} KB)"
            continue
            
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as response, open(filepath, 'wb') as out_file:
                out_file.write(response.read())
            status[filename] = f"Downloaded successfully ({filepath.stat().st_size // 1024} KB)"
        except Exception as e:
            status[filename] = f"Download deferred: {e}"
            
    return status

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    results = download_statutes()
    for k, v in results.items():
        print(f"[{k}] -> {v}")
