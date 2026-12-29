"""Read capabilities used by HTTP routes, retrieval and the library catalogue."""

import json
import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

Permission = Literal[
    "knowledge.search",
    "knowledge.context",
    "knowledge.read",
    "knowledge.propose",
    "knowledge.analyze",
    "knowledge.collaborate",
    "knowledge.audit",
]
AGENT_PREFIX = "rag_agent_"
DOCUMENT = re.compile(r"/api/v1/library/documents(?:/[0-9a-f]{32}(?:/sections/[0-9a-f]{32})?)?")


class AgentLimits(BaseModel, frozen=True, extra="forbid"):
    priority: Literal["interactive", "batch"] = "interactive"
    per_minute: int = Field(60, ge=1, le=3600)
    concurrent: int = Field(2, ge=1, le=32)
    context_bytes: int = Field(8192, ge=64, le=32768)


@dataclass(frozen=True)
class Reader:
    guest: bool = False
    agent_id: str | None = None
    name: str = ""
    limits: AgentLimits | None = None
    revision: str | None = None
    permissions: tuple[Permission, ...] = ()

    @classmethod
    def from_token(cls, row):
        return cls(
            agent_id=row["id"],
            name=row["name"],
            limits=AgentLimits.model_validate_json(row["limits"]),
            revision=row["revision"],
            permissions=tuple(json.loads(row["permissions"])),
        )

    @property
    def restricted(self):
        return self.guest or self.agent_id is not None

    @property
    def folders(self):
        """SQL predicate for the folders table aliased as f. Revoked grants match nothing."""
        if self.agent_id is not None:
            return (
                """f.enabled=1 AND f.id IN (
                    SELECT g.folder_id FROM agent_folders g JOIN agent_tokens t ON t.id=g.token_id
                    WHERE t.id=? AND t.revision=?)""",
                (self.agent_id, self.revision),
            )
        if self.guest:
            return "f.enabled=1 AND f.guest_access=1", ()
        return "f.enabled=1", ()

    def agent_allows(self, path):
        # An allowlist also excludes legacy operations in anonymous local mode.
        if path in (
            "/api/v1/auth/session",
            "/api/v1/library/home",
            "/health",
            "/api/v1/agent/tasks/batch",
            "/api/v1/agent/tasks/events",
        ):
            return True
        if path in ("/api/v1/agent/changes", "/api/v1/agent/changes/events") or re.fullmatch(
            r"/api/v1/agent/snapshots/[0-9a-f]{32}/decision", path
        ):
            return "knowledge.audit" in self.permissions and "knowledge.context" in self.permissions
        if re.fullmatch(r"/api/v1/agent/workspaces(?:/[0-9a-f]{32}(?:/pins)?)?", path):
            return (
                "knowledge.collaborate" in self.permissions and "knowledge.context" in self.permissions
            )
        if path == "/api/v1/agent/memories" or re.fullmatch(
            r"/api/v1/agent/memories/[0-9a-f]{32}", path
        ):
            return "knowledge.propose" in self.permissions
        if path == "/api/v1/context":
            return "knowledge.context" in self.permissions
        if path == "/api/v1/search":
            return "knowledge.search" in self.permissions
        return "knowledge.read" in self.permissions and bool(DOCUMENT.fullmatch(path))


FULL_READER = Reader()
