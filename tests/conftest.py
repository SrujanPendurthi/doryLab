import os
import subprocess
from pathlib import Path

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: needs llama.cpp build and DORY_GGUF")
    config.addinivalue_line("markers", "network: needs network access")


def pytest_collection_modifyitems(config, items):
    if os.environ.get("DORY_GGUF"):
        return
    skip = pytest.mark.skip(reason="DORY_GGUF unset")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def gguf():
    return Path(os.environ["DORY_GGUF"])


@pytest.fixture
def idle_llama_server():
    assert subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True).returncode != 0, "another llama-server is running"
    assert subprocess.run(["lsof", "-nP", "-iTCP:8083", "-sTCP:LISTEN"], capture_output=True).returncode != 0, "port 8083 is occupied"
