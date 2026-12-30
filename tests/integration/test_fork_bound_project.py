# -*- coding: utf-8 -*-
"""Forked subagents work in the project that the chat is bound to.

A chat can be bound to another project than the agent's default. A fork must
branch from the chat's repository, or the child misses the files it should
edit and its branch cannot be merged.

The mock LLM scripts the tool calls. The app, the HTTP calls between turns
and the git repositories are real, and the child reports its own ``pwd``.

API endpoints:
  - PUT  /api/chats/{chat_id}/project-dirs
  - POST /api/console/chat  (drives full agent turns)
  - POST /api/fork/agent    (called by spawn_subagent)
"""
from __future__ import annotations

import json
import subprocess
import threading
from http.server import HTTPServer
from pathlib import Path

import pytest
from helpers import (
    MOCK_LLM_PROVIDER_ID,
    MockLLMHandler,
    create_agent,
    default_http_timeout,
    delete_agent_quietly,
    register_mock_provider,
    unregister_mock_provider,
)

_HTTP_TIMEOUT = default_http_timeout(60.0)

_PARENT = "INTEG-FORK-PARENT"
_WORKER = "INTEG-FORK-WORKER"
_HELPER = "INTEG-FORK-HELPER"


class _ScriptedHandler(MockLLMHandler):
    """Make one scripted tool call per turn and keep the ``pwd`` output."""

    def _stream_completion(self):
        body = self._read_body()
        messages = body.get("messages", [])
        turn, position = None, -1
        for index, message in enumerate(messages):
            if message.get("role") != "user":
                continue
            for marker in self.server.script:
                if marker in str(message.get("content", "")):
                    turn, position = marker, index
        # Background title requests repeat the prompt but carry no tools.
        if turn is None or not body.get("tools"):
            self._stream_text("ok")
            return
        name, arguments = self.server.script[turn]
        results = [
            str(message.get("content", ""))
            for message in messages[position:]
            if message.get("role") == "tool"
        ]
        if results:
            self.server.results[turn] = results[-1]
            self._stream_text("done")
            return
        self.server.tool_call_name = name
        self.server.tool_call_arguments = json.dumps(arguments)
        self._stream_tool_call()


@pytest.fixture(scope="module")
def llm(app_server):
    """Register the scripted model for this module."""
    srv = HTTPServer(("127.0.0.1", 0), _ScriptedHandler)
    srv.script, srv.results = {}, {}
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    unregister_mock_provider(app_server, MOCK_LLM_PROVIDER_ID)
    register_mock_provider(
        app_server,
        f"http://127.0.0.1:{srv.server_address[1]}/v1",
    )
    yield srv
    unregister_mock_provider(app_server, MOCK_LLM_PROVIDER_ID)
    srv.shutdown()
    srv.server_close()


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _make_dir(path: Path, *, git: bool) -> Path:
    path.mkdir()
    if git:
        _git(path, "init", "-q")
        (path / f"{path.name}.txt").write_text("x", encoding="utf-8")
        _git(path, "add", "-A")
        _git(path, "commit", "-q", "-m", "init")
    return path.resolve()


def _worktrees(project: Path) -> list[Path]:
    root = project / ".qwenpaw" / "worktrees"
    return sorted(root.iterdir()) if root.is_dir() else []


def _spawn(task: str, fork: bool) -> tuple[str, dict]:
    return "spawn_subagent", {"task": task, "fork": fork, "timeout": 120}


def _ok(response):
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.integration
@pytest.mark.p1
@pytest.mark.parametrize(
    "case, chat_git, default_git, worker_forks, helper_forks",
    [
        ("default-git", True, True, True, None),
        ("default-plain", True, False, True, None),
        ("chat-plain", False, True, True, None),
        ("no-fork", True, True, False, None),
        ("fork-in-subagent", True, True, False, True),
        ("fork-in-fork", True, True, True, True),
    ],
)
def test_fork_uses_project_of_chat(
    app_server,
    llm,  # pylint: disable=redefined-outer-name
    tmp_path,
    case,
    chat_git,
    default_git,
    worker_forks,
    helper_forks,
):
    """The last child works in the chat's project, isolated if it forked.

    Test flow:
      1. Set the agent's default project and bind the chat to another one.
      2. Run a turn that spawns a worker, which may spawn a helper.
      3. Assert where the last child ran and which repository was used.
    """
    chat_project = _make_dir(tmp_path / "chat", git=chat_git)
    default_project = _make_dir(tmp_path / "default", git=default_git)
    agent_id = f"integ-fork-{case}"
    session = {
        "session_id": f"console:{agent_id}",
        "user_id": agent_id,
        "channel": "console",
    }
    pwd = ("execute_shell_command", {"command": "pwd"})
    llm.results.clear()
    llm.script = {_PARENT: _spawn(_WORKER, worker_forks), _WORKER: pwd}
    last = _WORKER
    if helper_forks is not None:
        llm.script[_WORKER] = _spawn(_HELPER, helper_forks)
        llm.script[_HELPER] = pwd
        last = _HELPER

    def call(method, path, body, timeout=_HTTP_TIMEOUT):
        return app_server.api_request(
            method,
            f"/api{path}",
            headers={"X-Agent-Id": agent_id},
            json=body,
            timeout=timeout,
        )

    create_agent(app_server, agent_id)
    try:
        dirs = {"project_dirs": [{"path": str(default_project)}]}
        _ok(call("PUT", "/workspace/project-directory/dirs", dirs))
        chat = _ok(call("POST", "/chats", {"name": case, **session}))
        dirs = {"project_dirs": [{"path": str(chat_project)}]}
        _ok(call("PUT", f"/chats/{chat['id']}/project-dirs", dirs))
        text = {"type": "text", "text": _PARENT}
        turn = call(
            "POST",
            "/console/chat",
            {
                **session,
                "input": [
                    {"role": "user", "type": "message", "content": [text]},
                ],
                "request_context": {"approval_level": "off"},
            },
            timeout=default_http_timeout(240.0),
        )
        assert turn.status_code == 200, app_server.logs_tail()
    finally:
        delete_agent_quietly(app_server, agent_id)

    forks = _worktrees(chat_project)
    expected = [worker_forks, helper_forks].count(True) if chat_git else 0
    assert len(forks) == expected, (forks, llm.results)
    assert not _worktrees(default_project)
    # Each fork is listed by the chat's repository, so it can be merged there.
    for path in forks:
        assert str(path) in _git(chat_project, "worktree", "list")
    ran_in = llm.results[last]
    if forks:
        assert any(str(path) in ran_in for path in forks), ran_in
    else:
        assert str(chat_project) in ran_in, ran_in
        assert "worktrees" not in ran_in, ran_in
