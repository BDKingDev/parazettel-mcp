"""The stdio facade must survive a request it does not understand.

MCP clients (Hermes among them) may send a capability probe such as
``server/discover`` before ``initialize``. MCP SDK 1.6.0 validated every
inbound message against its closed request union with no error handling, so an
unknown method killed the receive loop and the process exited without a reply
("Connection closed" on the client, at any point in the session). SDK 2.x answers
``-32601 Method not found`` and carries on. This pins that behaviour at the
process boundary, so an accidental SDK downgrade fails here and not live.
"""

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any


def _rpc(id_: int, method: str, params: dict[str, Any] | None = None) -> str:
    msg = {"jsonrpc": "2.0", "id": id_, "method": method, "params": params or {}}
    return json.dumps(msg) + "\n"


def test_unknown_method_before_initialize_gets_method_not_found(
    tmp_path: Path,
) -> None:
    env = dict(
        os.environ,
        PARAZETTEL_NOTES_DIR=str(tmp_path / "notes"),
        PARAZETTEL_INDEX_DB_PATH=str(tmp_path / "db" / "index.sqlite3"),
        PARAZETTEL_BACKEND_MODE="direct",
        PARAZETTEL_EMBEDDING_ENABLED="false",
        PARAZETTEL_LOG_LEVEL="WARNING",
    )
    env.pop("PYTHONPATH", None)
    proc = subprocess.Popen(
        [sys.executable, "-m", "parazettel_mcp.main"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
    )
    assert proc.stdin is not None
    proc.stdin.write(_rpc(0, "server/discover"))
    proc.stdin.write(
        _rpc(
            1,
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "probe", "version": "0"},
            },
        )
    )
    proc.stdin.write(
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
    )
    proc.stdin.write(_rpc(2, "tools/list"))
    proc.stdin.flush()

    # Read until the last request is answered, and only then close stdin:
    # closing it ends the session, and a server still starting up (a loaded
    # test run) would never answer. A fixed sleep here flaked for that reason.
    assert proc.stdout is not None
    lines: "queue.Queue[str | None]" = queue.Queue()

    def pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)  # stdout closed: the process is gone

    threading.Thread(target=pump, daemon=True).start()

    replies: dict[int, Any] = {}
    deadline = time.monotonic() + 60
    while 2 not in replies:
        try:
            line = lines.get(timeout=max(0.1, deadline - time.monotonic()))
        except queue.Empty:
            break
        if line is None or time.monotonic() > deadline:
            break
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if "id" in msg:
            replies[msg["id"]] = msg

    proc.stdin.close()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    assert proc.stderr is not None
    err = proc.stderr.read()

    assert 0 in replies, f"no reply to the unknown method; stderr:\n{err}"
    assert replies[0]["error"]["code"] == -32601, replies[0]
    assert "result" in replies.get(1, {}), f"initialize failed; stderr:\n{err}"
    tools = replies.get(2, {}).get("result", {}).get("tools")
    assert tools, f"tools/list never answered; stderr:\n{err}"
