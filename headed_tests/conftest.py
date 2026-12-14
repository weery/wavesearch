import socket
import threading
import time
from collections.abc import Iterator

import pytest
import uvicorn

from wavesearch.app.main import app


@pytest.fixture
def headed_api_url(monkeypatch, tmp_path) -> Iterator[str]:
    monkeypatch.setenv("WAVESEARCH_MUSIC_PROJECTS", str(tmp_path / "projects"))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 10
    while not server.started and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)

    if not server.started:
        server.should_exit = True
        thread.join(timeout=5)
        pytest.fail("FastAPI server did not start within 10 seconds.")

    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        assert not thread.is_alive(), "FastAPI server did not shut down cleanly."
