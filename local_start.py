"""Windows launcher for the prepared local environment."""
import os
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from urllib.request import urlopen

PORT = 8878
URL = f"http://127.0.0.1:{PORT}/"
OLLAMA = "http://127.0.0.1:11434/api/version"


def ready(url, marker):
    try:
        with urlopen(url, timeout=2) as response:
            return marker in response.read()
    except OSError:
        return False


def open_app():
    if "--no-browser" not in sys.argv:
        webbrowser.open(URL)


def wait_for_app():
    for _ in range(60):
        if ready(URL, b"MkDocs guide agent"):
            open_app()
            return
        time.sleep(0.5)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.environ["HF_HUB_OFFLINE"] = "1"
    if ready(URL, b"MkDocs guide agent"):
        open_app()
        sys.exit()
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", PORT))
        except OSError:
            probe.bind(("127.0.0.1", 0))
            PORT = probe.getsockname()[1]
            URL = f"http://127.0.0.1:{PORT}/"
    print("Open", URL)
    child = None
    try:
        if not ready(OLLAMA, b"version"):
            child = subprocess.Popen(["ollama", "serve"])
            for _ in range(30):
                if ready(OLLAMA, b"version"):
                    break
                time.sleep(0.5)
            else:
                sys.exit("Open Ollama and try again.")
        import uvicorn
        threading.Thread(target=wait_for_app, daemon=True).start()
        uvicorn.run("app:app", host="127.0.0.1", port=PORT)
    finally:
        if child is not None:
            child.terminate()


