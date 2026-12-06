"""Launch the optional screen on loopback only, without browser launch or telemetry."""

from importlib.resources import as_file, files
from importlib.util import find_spec
import subprocess
import sys


def launch(port: int = 8501) -> int:
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535.")
    if find_spec("streamlit") is None:
        raise RuntimeError("The local screen requires optional dependencies: pip install 'pghd-ready[ui]'.")
    with as_file(files("pghd_ready.local_ui").joinpath("app.py")) as script:
        command = [sys.executable, "-m", "streamlit", "run", str(script),
                   "--server.address=127.0.0.1", f"--server.port={port}", "--server.headless=true",
                   "--browser.serverAddress=127.0.0.1", "--browser.gatherUsageStats=false",
                   "--server.fileWatcherType=none", "--server.enableStaticServing=false", "--server.maxUploadSize=20",
                   "--server.enableCORS=true", "--server.enableXsrfProtection=true", "--client.toolbarMode=minimal"]
        return subprocess.call(command)
