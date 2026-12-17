"""Versioned data shared by dataset import, storage, and training."""

from hashlib import sha256
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    NonNegativeInt,
    PositiveInt,
    StringConstraints,
    ValidationError,
    model_validator,
)
from pydantic_core import PydanticCustomError


def _non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("Value must contain non-whitespace text")
    return value


NonBlank = Annotated[str, AfterValidator(_non_blank)]
Sha256Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
DatasetFormat = Literal["messages_jsonl", "alpaca_jsonl"]
type JsonValue = dict[str, JsonValue] | list[JsonValue] | str | bool | int | FiniteFloat | None


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class ArtifactRef(_Contract):
    """Identity and size of an exact byte sequence, independent of storage."""

    sha256: Sha256Digest
    size_bytes: NonNegativeInt

    @classmethod
    def from_bytes(cls, payload: bytes) -> Self:
        return cls(sha256=sha256(payload).hexdigest(), size_bytes=len(payload))


SourceContainer = Literal["jsonl", "json_array", "csv", "tsv"]
ColumnName = Annotated[NonBlank, Field(max_length=256)]


class ColumnMapping(_Contract):
    """An explicit, replayable mapping. Field names are literal top-level keys, never expressions."""

    container: SourceContainer
    prompt: ColumnName | None = None
    response: ColumnName | None = None
    context: ColumnName | None = None
    system: ColumnName | None = None
    messages: ColumnName | None = None

    @model_validator(mode="after")
    def check_layout(self) -> Self:
        fields = [name for name in (self.prompt, self.response, self.context, self.system) if name is not None]
        if self.messages is not None:
            if fields:
                raise ValueError("Map either messages or text columns")
        elif not self.prompt or not self.response or len(fields) != len(set(fields)):
            raise ValueError("Choose separate prompt, response and optional columns")
        return self


class RemoteSourceProvenance(_Contract):
    """Verified by a provider adapter, never accepted from a client request."""

    provider: Literal["hugging_face", "kaggle"]
    dataset_id: Annotated[NonBlank, Field(max_length=200)]
    revision: Annotated[NonBlank, Field(max_length=128)]
    file_path: Annotated[NonBlank, Field(max_length=512)] | None = None
    config: Annotated[NonBlank, Field(max_length=128)] | None = None
    split: Annotated[NonBlank, Field(max_length=128)] | None = None
    offset: NonNegativeInt | None = None
    length: PositiveInt | None = None

    @model_validator(mode="after")
    def check_selection(self) -> Self:
        sample = (self.config, self.split, self.offset, self.length)
        if self.file_path is not None:
            if any(value is not None for value in sample):
                raise ValueError("Choose either a file or a split sample")
        elif any(value is None for value in sample):
            raise ValueError("A split sample needs a configuration, split, offset and length")
        return self


class DatasetSource(_Contract):
    source_id: NonBlank
    filename: NonBlank
    format: DatasetFormat | Literal["mapped"]
    artifact: ArtifactRef
    # Existing version checksums must remain byte-for-byte identical.
    mapping: Annotated[ColumnMapping | None, Field(exclude_if=lambda value: value is None)] = None
    provenance: Annotated[RemoteSourceProvenance | None, Field(exclude_if=lambda value: value is None)] = None

    @model_validator(mode="after")
    def check_mapping(self) -> Self:
        if (self.format == "mapped") != (self.mapping is not None):
            raise ValueError("Only mapped sources must carry their mapping")
        return self


class SourceRow(_Contract):
    source_id: NonBlank
    line_number: PositiveInt


class ToolDefinition(_Contract):
    name: NonBlank
    description: str | None = None
    parameters: dict[str, JsonValue]


class ToolCall(_Contract):
    id: NonBlank
    name: NonBlank
    arguments: dict[str, JsonValue]


class TextMessage(_Contract):
    role: Literal["system", "user"]
    content: NonBlank


class AssistantMessage(_Contract):
    role: Literal["assistant"]
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()

    @model_validator(mode="after")
    def require_response(self) -> Self:
        if not self.tool_calls and not (self.content and self.content.strip()):
            raise PydanticCustomError(
                "missing_assistant_response", "An assistant message needs text or a tool call"
            )
        return self


class ToolResult(_Contract):
    role: Literal["tool"]
    tool_call_id: NonBlank
    content: str


Message = Annotated[TextMessage | AssistantMessage | ToolResult, Field(discriminator="role")]


class ConversationRow(_Contract):
    row_id: NonBlank
    source: SourceRow
    messages: Annotated[tuple[Message, ...], Field(min_length=1)]
    tools: tuple[ToolDefinition, ...] = ()

    @model_validator(mode="after")
    def validate_conversation(self) -> Self:
        if not any(message.role == "user" for message in self.messages):
            raise PydanticCustomError("missing_user_message", "The row needs a user message")
        if not any(message.role == "assistant" for message in self.messages):
            raise PydanticCustomError(
                "missing_assistant_response", "The row needs an assistant response"
            )

        seen_calls: set[str] = set()
        pending_calls: set[str] = set()
        for index, message in enumerate(self.messages):
            if isinstance(message, AssistantMessage):
                for call in message.tool_calls:
                    if call.id in seen_calls:
                        raise PydanticCustomError(
                            "duplicate_tool_call_id", "Tool call ID {id} is repeated", {"id": call.id}
                        )
                    seen_calls.add(call.id)
                    pending_calls.add(call.id)
            elif isinstance(message, ToolResult):
                if message.tool_call_id not in pending_calls:
                    raise ValidationError.from_exception_data(type(self).__name__, [{
                        "type": PydanticCustomError(
                            "unmatched_tool_result",
                            "Tool result has no pending call with ID {id}",
                            {"id": message.tool_call_id},
                        ),
                        "loc": ("messages", index, "tool_call_id"),
                        "input": message.tool_call_id,
                    }])
                pending_calls.remove(message.tool_call_id)
        return self


class ValidationIssue(_Contract):
    code: Literal[
        "invalid_json",
        "invalid_row",
        "missing_user_message",
        "missing_assistant_response",
        "duplicate_tool_call_id",
        "unmatched_tool_result",
    ]
    message: NonBlank
    field_path: tuple[str | NonNegativeInt, ...] = ()


class RejectedRow(_Contract):
    source: SourceRow
    issues: Annotated[tuple[ValidationIssue, ...], Field(min_length=1)]
    raw_text: str | None = None


class ValidationSummary(_Contract):
    total_rows: NonNegativeInt
    accepted_rows: NonNegativeInt
    rejected_rows: NonNegativeInt

    @model_validator(mode="after")
    def check_counts(self) -> Self:
        if self.total_rows != self.accepted_rows + self.rejected_rows:
            raise ValueError("Total rows must equal accepted rows plus rejected rows")
        return self


class DatasetShard(_Contract):
    artifact: ArtifactRef
    row_count: PositiveInt


SplitRole = Literal["train", "validation", "test"]
SPLIT_ROLES: tuple[SplitRole, ...] = ("train", "validation", "test")
SplitSeed = Annotated[int, Field(ge=0, le=2**31 - 1)]


class SplitParent(_Contract):
    """The exact version a split was drawn from. It has the same shape as a training DatasetVersionRef."""

    dataset_id: NonBlank
    version_id: NonBlank
    manifest: ArtifactRef


class SplitMember(_Contract):
    role: SplitRole
    dataset_id: NonBlank
    version_id: NonBlank


class SplitDerivation(_Contract):
    """One of three versions published together from a parent version."""

    kind: Literal["split"]
    splitter_version: Literal[1, 2]
    parent: SplitParent
    role: SplitRole
    seed: SplitSeed
    balance_test_kinds: bool
    plan_sha256: Sha256Digest
    members: tuple[SplitMember, SplitMember, SplitMember]

    @model_validator(mode="after")
    def check_members(self) -> Self:
        if tuple(member.role for member in self.members) != SPLIT_ROLES:
            raise ValueError("Split members must be train, validation, and test, in that order")
        if len({member.dataset_id for member in self.members}) != 3:
            raise ValueError("Each split must be a separate dataset")
        return self


class DatasetManifest(_Contract):
    """Frozen description of one committed dataset version."""

    schema_version: Annotated[int, Field(ge=1, le=4)]
    dataset_id: NonBlank
    version_id: NonBlank
    version_number: PositiveInt
    parent_version_id: NonBlank | None = None
    name: NonBlank
    created_at: AwareDatetime
    sources: Annotated[tuple[DatasetSource, ...], Field(min_length=1)]
    shards: Annotated[tuple[DatasetShard, ...], Field(min_length=1)]
    validation: ValidationSummary
    rejection_report: ArtifactRef | None = None
    # Omitted when absent, so schema 1 manifests keep their exact bytes and checksums.
    derivation: Annotated[SplitDerivation | None, Field(exclude_if=lambda value: value is None)] = None

    @model_validator(mode="after")
    def check_manifest(self) -> Self:
        remote = any(source.provenance is not None for source in self.sources)
        mapped = any(source.mapping is not None for source in self.sources)
        expected_schema = 4 if remote else 3 if mapped else 2 if self.derivation is not None else 1
        if self.schema_version != expected_schema:
            raise ValueError("The schema version must match source provenance, mapping and split lineage")
        if self.derivation is not None:
            member = self.derivation.members[SPLIT_ROLES.index(self.derivation.role)]
            if (member.dataset_id, member.version_id) != (self.dataset_id, self.version_id):
                raise ValueError("A split must list itself as the member for its role")
            if self.derivation.parent.dataset_id == self.dataset_id:
                raise ValueError("A split is a new dataset, separate from its parent")
        if (self.version_number == 1) != (self.parent_version_id is None):
            raise ValueError("Only the first version can omit a parent version ID")
        if self.version_id == self.parent_version_id:
            raise ValueError("A dataset version cannot be its own parent")
        if len({source.source_id for source in self.sources}) != len(self.sources):
            raise ValueError("Source IDs must be unique within a manifest")
        if sum(shard.row_count for shard in self.shards) != self.validation.accepted_rows:
            raise ValueError("Shard row counts must add up to the accepted row count")
        if bool(self.validation.rejected_rows) != (self.rejection_report is not None):
            raise ValueError("A rejection report is required exactly when rows were rejected")
        return self
