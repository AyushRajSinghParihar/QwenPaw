# -*- coding: utf-8 -*-
"""Tests for fork router request and workspace helpers."""
# pylint: disable=protected-access,redefined-outer-name,unused-argument
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from qwenpaw.app.routers import fork as fork_module


# ---------------------------------------------------------------------------
# _enforce_localhost
# ---------------------------------------------------------------------------


class TestEnforceLocalhost:
    def test_localhost_allowed(self):
        request = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))
        fork_module._enforce_localhost(request)  # must not raise

    def test_ipv6_loopback_allowed(self):
        request = SimpleNamespace(client=SimpleNamespace(host="::1"))
        fork_module._enforce_localhost(request)  # must not raise

    def test_no_client_allowed(self):
        request = SimpleNamespace(client=None)
        fork_module._enforce_localhost(request)  # must not raise

    def test_remote_rejected(self):
        request = SimpleNamespace(client=SimpleNamespace(host="10.0.0.5"))
        with pytest.raises(HTTPException) as exc_info:
            fork_module._enforce_localhost(request)
        assert exc_info.value.status_code == 403
        assert "localhost-only" in exc_info.value.detail


# ---------------------------------------------------------------------------
# _get_project_dir
# ---------------------------------------------------------------------------


class TestGetProjectDir:
    def test_missing_agent_raises_404(self, monkeypatch):
        def boom(agent_id):
            raise KeyError(agent_id)

        monkeypatch.setattr(fork_module, "load_agent_config", boom)
        with pytest.raises(HTTPException) as exc_info:
            fork_module._get_project_dir("ghost")
        assert exc_info.value.status_code == 404

    def test_git_project_dir_returned(self, tmp_path, monkeypatch):
        project = tmp_path / "proj"
        project.mkdir()
        (project / ".git").mkdir()
        config = SimpleNamespace(project_dir=str(project), workspace_dir="")
        monkeypatch.setattr(
            fork_module,
            "load_agent_config",
            lambda aid: config,
        )
        assert fork_module._get_project_dir("a1") == project.resolve()

    def test_workspace_fallback_when_no_project_dir(
        self,
        tmp_path,
        monkeypatch,
    ):
        workspace = tmp_path / "ws"
        workspace.mkdir()
        (workspace / ".git").mkdir()
        config = SimpleNamespace(project_dir="", workspace_dir=str(workspace))
        monkeypatch.setattr(
            fork_module,
            "load_agent_config",
            lambda aid: config,
        )
        assert fork_module._get_project_dir("a1") == workspace.resolve()

    def test_non_git_dir_returns_none(self, tmp_path, monkeypatch):
        project = tmp_path / "plain"
        project.mkdir()
        config = SimpleNamespace(project_dir=str(project), workspace_dir="")
        monkeypatch.setattr(
            fork_module,
            "load_agent_config",
            lambda aid: config,
        )
        assert fork_module._get_project_dir("a1") is None

    def test_missing_dir_returns_none(self, tmp_path, monkeypatch):
        config = SimpleNamespace(
            project_dir=str(tmp_path / "gone"),
            workspace_dir="",
        )
        monkeypatch.setattr(
            fork_module,
            "load_agent_config",
            lambda aid: config,
        )
        assert fork_module._get_project_dir("a1") is None


class TestBoundProjectDir:
    """The requested directory is checked against the chat's own list."""

    @pytest.fixture
    def repos(self, tmp_path, monkeypatch):
        for name in ("bound", "extra", "default", "workspace"):
            (tmp_path / name / ".git").mkdir(parents=True)
        config = SimpleNamespace(
            project_dir=str(tmp_path / "default"),
            workspace_dir=str(tmp_path / "workspace"),
        )
        monkeypatch.setattr(
            fork_module,
            "load_agent_config",
            lambda aid: config,
        )
        return tmp_path.resolve()

    @staticmethod
    def _resolve(repos, requested, bound=("bound", "extra")):
        dirs = None
        if bound is not None:
            dirs = [{"path": str(repos / name)} for name in bound]
        path = None if requested is None else str(repos / requested)
        return fork_module._get_project_dir("a1", dirs, path)

    @pytest.mark.parametrize(
        "requested, bound, expected",
        [
            ("bound", ("bound", "extra"), "bound"),
            ("extra", ("bound", "extra"), "extra"),
            (None, ("bound", "extra"), "bound"),
            ("bound/../extra", ("bound", "extra"), "extra"),
            ("default", None, "default"),
            (None, None, "default"),
            # An empty list is an explicit choice, not "use the default".
            (None, (), "workspace"),
        ],
    )
    def test_bound_dir_is_used(self, repos, requested, bound, expected):
        assert self._resolve(repos, requested, bound) == repos / expected

    @pytest.mark.parametrize(
        "requested, bound",
        [
            ("default", ("bound",)),
            ("workspace", ("bound",)),
            ("bound", None),
            (".", ("bound",)),
            ("bound/../default", ("bound",)),
            ("bound/nested", ("bound",)),
            ("bound/.qwenpaw/worktrees", ("bound",)),
            ("bound/.qwenpaw/worktrees/a/nested", ("bound",)),
            ("default/.qwenpaw/worktrees/a", ("bound",)),
            ("missing", ("bound",)),
        ],
    )
    def test_unbound_dir_is_never_used(self, repos, requested, bound):
        for path in (
            "bound/nested/.git",
            "bound/.qwenpaw/worktrees/a/nested/.git",
            "default/.qwenpaw/worktrees/a/.git",
        ):
            (repos / path).mkdir(parents=True)
        assert self._resolve(repos, requested, bound) is None

    def test_symlinks_are_compared_by_target(self, repos):
        (repos / "link").symlink_to(repos / "bound")
        (repos / "bound" / "escape").symlink_to(repos / "default")

        assert self._resolve(repos, "link") == repos / "bound"
        assert self._resolve(repos, "bound", ("link",)) == repos / "bound"
        assert self._resolve(repos, "bound/escape") is None

    def test_fork_worktree_maps_to_its_repository(self, repos):
        (repos / "bound/.qwenpaw/worktrees/a").mkdir(parents=True)
        requested = "bound/.qwenpaw/worktrees/a"
        assert self._resolve(repos, requested) == repos / "bound"

    def test_plain_bound_dir_does_not_use_another_repo(self, repos):
        (repos / "plain").mkdir()
        assert self._resolve(repos, "plain", ("plain", "bound")) is None
        assert self._resolve(repos, None, ("plain", "bound")) is None


class TestGetSessionProjectDirs:
    @staticmethod
    def _workspace(*chats):
        by_key = {
            (chat.session_id, chat.user_id, chat.channel): chat
            for chat in chats
        }

        class Manager:
            async def get_chat_by_identity(self, *key):
                return by_key.get(key)

        return SimpleNamespace(chat_manager=Manager())

    @staticmethod
    def _chat(session_id, user_id, channel, dirs=None, root=None):
        meta = {"runtime_context": {"project_dirs": dirs}} if dirs else {}
        return SimpleNamespace(
            session_id=session_id,
            user_id=user_id,
            channel=channel,
            meta=meta,
            root_session_id=root,
        )

    @staticmethod
    def _request(session_id, user_id, channel=None, **root):
        return fork_module.ForkAgentRequest(
            agent_id="a1",
            parent_session_id=session_id,
            user_id=user_id,
            channel=channel,
            **root,
        )

    @pytest.mark.asyncio
    async def test_chat_binding_is_read_for_its_owner(self):
        workspace = self._workspace(
            self._chat("s", "u1", "console", ["/one"]),
            self._chat("s", "u2", "console", ["/two"]),
            self._chat("s", "u3", "console"),
        )
        read = fork_module._get_session_project_dirs
        assert await read(workspace, self._request("s", "u1")) == ["/one"]
        assert await read(workspace, self._request("s", "u2")) == ["/two"]
        assert await read(workspace, self._request("s", "u3")) is None
        assert await read(workspace, self._request("gone", "u1")) is None

    @pytest.mark.asyncio
    async def test_subagent_uses_the_binding_of_its_root_chat(self):
        workspace = self._workspace(
            self._chat("root", "owner", "dingtalk", ["/one"]),
            self._chat("sub-1", "default", "console", root="root"),
        )
        request = self._request(
            "sub-1",
            "default",
            "console",
            root_user_id="owner",
            root_channel="dingtalk",
        )
        dirs = await fork_module._get_session_project_dirs(workspace, request)
        assert dirs == ["/one"]


class TestGetWorkspace:
    @pytest.mark.asyncio
    async def test_returns_available_workspace(self):
        workspace = SimpleNamespace(
            session=object(),
            transcript_store=object(),
        )

        class Manager:
            async def get_agent(self, _agent_id):
                return workspace

        request = SimpleNamespace(
            app=SimpleNamespace(
                state=SimpleNamespace(multi_agent_manager=Manager()),
            ),
        )

        assert await fork_module._get_workspace(request, "a1") is workspace

    @pytest.mark.asyncio
    async def test_rejects_unavailable_storage(self):
        workspace = SimpleNamespace(session=None, transcript_store=None)

        class Manager:
            async def get_agent(self, _agent_id):
                return workspace

        request = SimpleNamespace(
            app=SimpleNamespace(
                state=SimpleNamespace(multi_agent_manager=Manager()),
            ),
        )

        with pytest.raises(HTTPException) as exc_info:
            await fork_module._get_workspace(request, "a1")
        assert exc_info.value.status_code == 503
