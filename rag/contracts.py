"""Request constraints shared by HTTP, function calls and MCP."""

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, field_validator

LibraryID = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
ChunkIDs = Annotated[list[LibraryID], Field(max_length=128)]
IDs = Annotated[list[LibraryID], Field(max_length=50)]


class Filters(BaseModel):
    allow_degrade: bool = Field(
        True, description="负载过高时允许简化检索。关闭后繁忙时会返回服务繁忙。"
    )
    folder_ids: IDs | None = Field(
        None, description="仅查询这些文件夹，与 folder_id 和授权范围取交集。"
    )
    doc_ids: IDs | None = Field(None, description="限定文档 ID。")
    section_ids: IDs | None = Field(None, description="限定章节 ID。")
    exclude_doc_ids: IDs = Field(default_factory=list, description="跳过已读文档。")
    exclude_chunk_ids: ChunkIDs = Field(default_factory=list, description="跳过已读切片，不带入本轮。")


MemoryKind = Literal[
    "working", "session", "episode", "semantic", "procedure", "preference", "failure", "project"
]


class MemoryDraft(BaseModel, extra="forbid", strict=True):
    folder_id: LibraryID
    memory_kind: MemoryKind = "semantic"
    project_id: str = Field("", max_length=80)
    expires_on: str | None = Field(None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    evidence_chunk_ids: list[LibraryID] = Field(default_factory=list, max_length=32)
    supersedes: LibraryID | None = None
    merge_from: list[LibraryID] = Field(default_factory=list, max_length=16)

    @field_validator("expires_on")
    @classmethod
    def valid_expiry(cls, value):
        if value and date.fromisoformat(value) < date.today():
            raise ValueError("有效期不能早于今天。")
        return value

    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=48)]
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=16000)]


class Pin(BaseModel, extra="forbid"):
    chunk_ids: list[LibraryID] = Field(min_length=1, max_length=32)
    state: Literal["lead", "review", "conflict", "confirmed"] = "lead"


class ContextOptions(BaseModel):
    workspace_id: LibraryID | None = None
    entity: str = Field("", max_length=128)
    hops: int = Field(2, ge=1, le=3)
    media_kind: Literal["image", "subtitle", "video", "table", "formula", "code"] | None = None
    similar_to: LibraryID | None = None
    memory_kind: MemoryKind | None = None
    route: Literal[
        "auto", "keyword", "hybrid", "facts", "memory", "graph", "global", "media", "live", "skip"
    ] = "auto"
    context_mode: Literal["balanced", "brief", "research", "audit"] = "balanced"
    window_tokens: int | None = Field(None, ge=1, le=2000000)
    reserved_tokens: int = Field(0, ge=0, le=2000000)
    questions: list[Annotated[str, Field(min_length=1, max_length=512, pattern=r"\S")]] = Field(
        default_factory=list, max_length=6
    )
    check_counterexamples: bool = False
    purpose: Literal["answer", "configure", "execute"] = "answer"
    project_id: str = Field("", max_length=80)
    subject: str = Field("", max_length=80)
    properties: list[Annotated[str, Field(min_length=1, max_length=48)]] = Field(
        default_factory=list, max_length=12
    )
    as_of: str | None = Field(None, pattern=r"^\d{4}-\d{2}-\d{2}$")

    @field_validator("as_of")
    @classmethod
    def valid_day(cls, value):
        if value is not None:
            date.fromisoformat(value)
        return value


class DecisionNote(BaseModel, extra="forbid"):
    model: str = Field("", max_length=96)
    outcome: Literal["answered", "held", "executed", "failed"]
    conclusion: str = Field(min_length=1, max_length=4096, pattern=r"\S")
