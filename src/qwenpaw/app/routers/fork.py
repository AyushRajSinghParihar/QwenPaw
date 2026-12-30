# -*- coding: utf-8 -*-
"""Fork subagent API endpoint.

POST /fork/agent — prepare a forked session + git worktree
for spawn_subagent(fork=True).
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Optional
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from ...config.config import load_agent_config
from ...services.project_directory import (
    agent_project_dirs_from_config,
    normalize_dir_entry,
    normalize_dir_entry_list,
    session_project_dirs_raw_from_meta,
)
from ...utils.io_utils import run_sync_io
from ..channels.schema import DEFAULT_CHANNEL

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/fork", tags=["fork"])

_WORKTREE_BASE = ".qwenpaw/worktrees"

_LOCALHOST_ADDRS = {"127.0.0.1", "::1", "localhost"}


class ForkAgentRequest(BaseModel):
    agent_id: str
    parent_session_id: str
    user_id: Optional[str] = None
    channel: Optional[str] = None
    # Primary project directory of the parent's running turn.
    project_dir: Optional[str] = None
    # Owner of the root chat, which can differ from a subagent parent's own.
    root_user_id: Optional[str] = None
    root_channel: Optional[str] = None


class ForkAgentResponse(BaseModel):
    fork_session_id: str
    worktree_path: str
    worktree_branch: str


def _enforce_localhost(request: Request) -> None:
    """Reject non-localhost callers."""
    client = request.client
    if client and client.host not in _LOCALHOST_ADDRS:
        raise HTTPException(
            status_code=403,
            detail="Fork endpoint is localhost-only",
        )


async def _get_session_project_dirs(
    workspace,
    req: ForkAgentRequest,
) -> Optional[list]:
    """Read the directories bound to the parent chat, or None if unset.

    A subagent's chat binds nothing itself, so its root chat decides.
    """
    find_chat = workspace.chat_manager.get_chat_by_identity
    channel = req.channel or DEFAULT_CHANNEL
    chat = await find_chat(req.parent_session_id, req.user_id or "", channel)
    dirs = session_project_dirs_raw_from_meta(chat.meta) if chat else None
    if dirs is None and chat and chat.root_session_id:
        chat = await find_chat(
            chat.root_session_id,
            req.root_user_id or "",
            req.root_channel or channel,
        )
        dirs = session_project_dirs_raw_from_meta(chat.meta) if chat else None
    return dirs


def _get_project_dir(
    agent_id: str,
    session_dirs: Optional[list] = None,
    requested: Optional[str] = None,
) -> Optional[Path]:
    """Resolve the project directory for fork operations.

    The chat's own directories replace the agent's defaults, and the
    workspace is used when neither is set. *requested* must be one of
    these directories, or a fork worktree of one (nested forks branch from
    the main checkout). Without it the primary directory is used.

    Returns the directory as a Path if it is a git repository,
    or None for an in-place fork. Another repository is never substituted.
    """
    try:
        config = load_agent_config(agent_id)
    except Exception as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Agent '{agent_id}' not found: {exc}",
        ) from exc

    bound = normalize_dir_entry_list(
        agent_project_dirs_from_config(config)
        if session_dirs is None
        else session_dirs,
    ) or normalize_dir_entry_list([config.workspace_dir])
    wanted = normalize_dir_entry(requested)
    if wanted is not None:
        bound = [
            entry
            for entry in bound
            if entry.key == wanted.key
            or wanted.path.parent == (entry.path / _WORKTREE_BASE).resolve()
        ]
    if not bound:
        logger.warning(
            "Forking in place: the project directory is not bound to the chat",
        )
        return None
    candidate = bound[0].path

    if not candidate.is_dir():
        return None
    if not (candidate / ".git").exists():
        return None
    return candidate


async def _get_workspace(request: Request, agent_id: str):
    """Return the live workspace that owns the session database."""
    manager = getattr(request.app.state, "multi_agent_manager", None)
    if manager is None:
        raise HTTPException(
            status_code=500,
            detail="MultiAgentManager not initialized",
        )
    try:
        workspace = await manager.get_agent(agent_id)
    except Exception as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Agent '{agent_id}' not found: {exc}",
        ) from exc
    if workspace.session is None or workspace.transcript_store is None:
        raise HTTPException(
            status_code=503,
            detail="Agent session storage is not available",
        )
    return workspace


async def _create_worktree(
    project_dir: Path,
    worktree_id: str,
) -> tuple[Path, str]:
    """Create git worktree at <project_dir>/.qwenpaw/worktrees/<id>.

    Returns (worktree_path, branch_name).
    """
    branch = f"fork/{worktree_id}"
    worktree_path = project_dir / _WORKTREE_BASE / worktree_id
    worktree_path.parent.mkdir(parents=True, exist_ok=True)

    proc = await asyncio.create_subprocess_exec(
        "git",
        "worktree",
        "add",
        str(worktree_path),
        "-b",
        branch,
        cwd=str(project_dir),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, stderr = await asyncio.wait_for(
            proc.communicate(),
            timeout=60,
        )
    except asyncio.TimeoutError as exc:
        proc.kill()
        await proc.wait()
        raise HTTPException(
            status_code=500,
            detail="git worktree add timed out (60s)",
        ) from exc
    if proc.returncode != 0:
        detail = stderr.decode("utf-8", errors="replace").strip()
        raise HTTPException(
            status_code=500,
            detail=f"git worktree add failed: {detail}",
        )

    logger.info(
        "Created worktree: %s branch=%s",
        worktree_path,
        branch,
    )
    _copy_worktreeinclude_files(project_dir, worktree_path)
    return worktree_path, branch


def _copy_worktreeinclude_files(src: Path, dst: Path) -> None:
    """Copy files listed in .worktreeinclude into the worktree."""
    include_file = src / ".worktreeinclude"
    if not include_file.exists():
        return

    import shutil

    src_resolved = src.resolve()
    dst_resolved = dst.resolve()

    for line in include_file.read_text(
        encoding="utf-8",
    ).splitlines():
        name = line.strip()
        if not name or name.startswith("#"):
            continue
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            logger.warning(
                "Skipping unsafe .worktreeinclude path: %s",
                name,
            )
            continue
        src_file = (src / rel).resolve()
        dst_file = (dst / rel).resolve()
        try:
            src_file.relative_to(src_resolved)
            dst_file.relative_to(dst_resolved)
        except ValueError:
            logger.warning(
                "Skipping worktreeinclude outside project: %s",
                name,
            )
            continue
        if src_file.is_file():
            try:
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(src_file), str(dst_file))
            except OSError as exc:
                logger.warning(
                    "Failed to copy %s: %s",
                    src_file,
                    exc,
                )


@router.post("/agent", response_model=ForkAgentResponse)
async def fork_agent(
    req: ForkAgentRequest,
    request: Request,
) -> ForkAgentResponse:
    """Prepare a forked subagent: copy session state + optional worktree.

    This endpoint is internal (localhost-only) and called by
    ``spawn_subagent(fork=True)`` in the tool layer.

    The fork inherits completed transcript messages and persisted agent
    context. Process-local mode state is intentionally not copied.
    """
    _enforce_localhost(request)

    workspace = await _get_workspace(request, req.agent_id)
    project_dir = await run_sync_io(
        _get_project_dir,
        req.agent_id,
        await _get_session_project_dirs(workspace, req),
        req.project_dir,
    )
    user_id = req.user_id or ""
    channel = req.channel or ""

    # Import a legacy parent on first access before cloning from the DB.
    await workspace.session.get_session_state_dict(
        req.parent_session_id,
        user_id,
        channel,
    )

    fork_id = str(uuid4())[:8]
    fork_session_id = f"sub-{fork_id}"

    cloned = await run_sync_io(
        workspace.transcript_store.clone_session,
        source_session_id=req.parent_session_id,
        source_user_id=user_id,
        source_channel=channel,
        target_session_id=fork_session_id,
        target_user_id=user_id,
        target_channel=channel,
    )
    if not cloned:
        await run_sync_io(
            workspace.transcript_store.write_runtime_state,
            session_id=fork_session_id,
            user_id=user_id,
            channel=channel,
            state={},
        )

    worktree_path = ""
    worktree_branch = ""

    if project_dir is not None:
        wt_path, wt_branch = await _create_worktree(
            project_dir,
            fork_id,
        )
        worktree_path = str(wt_path)
        worktree_branch = wt_branch

    return ForkAgentResponse(
        fork_session_id=fork_session_id,
        worktree_path=worktree_path,
        worktree_branch=worktree_branch,
    )
