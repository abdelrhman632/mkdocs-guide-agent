"""Start the local web app after completing the README setup."""
import os
from pathlib import Path

import uvicorn

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    if not all(Path(".cache", name + ext).exists()
               for name in ("docs", "images") for ext in (".faiss", ".json")):
        raise SystemExit("Build the indexes with python retrieval.py first.")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    uvicorn.run("app:app", host="127.0.0.1", port=8766)
