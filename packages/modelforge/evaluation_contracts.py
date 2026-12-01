"""Versioned contracts for evaluating a pinned model on a pinned conversation suite."""

from collections.abc import Iterable
from typing import Annotated, Literal, Self

from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from .dataset_contracts import ArtifactRef, AssistantMessage, Message, NonBlank, Sha256Digest, ToolDefinition, _Contract
from .training_contracts import (
    BaseModelRef,
    DatasetVersionRef,
    GitRevision,
    ModelArtifactManifest,
    Precision,
    Quantization,
    RecipeRef,
    RuntimeFingerprint,
    TemplateArguments,
    _canonical_sha256,
)

SCORER_VERSION = 1
MaxNewTokens = Annotated[int, Field(ge=1, le=2048)]
CaseKind = Literal["json", "tool_call", "text"]
CASE_KINDS: tuple[CaseKind, ...] = ("json", "tool_call", "text")


class EvalBaseTarget(_Contract):
    kind: Literal["base"]
    recipe: RecipeRef
    quantization: Quantization | None = None


class EvalAdapterTarget(_Contract):
    kind: Literal["adapter"]
    run_id: NonBlank


class EvalRequest(_Contract):
    kind: Literal["eval"]
    suite: DatasetVersionRef
    target: Annotated[EvalBaseTarget | EvalAdapterTarget, Field(discriminator="kind")]
    max_new_tokens: MaxNewTokens = 256
    output_label: NonBlank | None = None


class EvalProtocol(_Contract):
    """Resolved inference and scoring settings shared by both sides of a comparison."""

    schema_version: Literal[1] = 1
    suite: DatasetVersionRef
    recipe: RecipeRef
    base_model: BaseModelRef
    tokenizer_revision: GitRevision
    chat_template_sha256: Sha256Digest
    chat_template_kwargs: TemplateArguments
    quantization: Quantization
    precision: Precision
    max_seq_length: PositiveInt
    decoding: Literal["greedy"] = "greedy"
    max_new_tokens: MaxNewTokens
    batch_size: Literal[1] = 1
    scorer_version: Literal[1] = SCORER_VERSION
    runtime_id: NonBlank

    def fingerprint(self) -> str:
        return _canonical_sha256(self.model_dump(mode="json"))


class EvalBaseModel(_Contract):
    kind: Literal["base"]
    base_model: BaseModelRef


class EvalAdapterModel(_Contract):
    """The identity and lineage read from the exact adapter manifest at submission."""

    kind: Literal["adapter"]
    run_id: NonBlank
    manifest: ArtifactRef
    base_model: BaseModelRef
    recipe: RecipeRef

    @classmethod
    def from_manifest(cls, payload: bytes) -> Self:
        manifest = ModelArtifactManifest.model_validate_json(payload)
        return cls(kind="adapter", run_id=manifest.run_id, manifest=ArtifactRef.from_bytes(payload),
                   base_model=manifest.base_model, recipe=manifest.resolved_config.recipe.ref)


class EvalCase(_Contract):
    row_id: NonBlank
    kind: CaseKind
    messages: Annotated[tuple[Message, ...], Field(min_length=1)]
    tools: tuple[ToolDefinition, ...] = ()
    expected: AssistantMessage


class EvalFieldResult(_Contract):
    field: str
    correct: bool


class EvalCaseResult(_Contract):
    row_id: NonBlank
    kind: CaseKind
    prompt_sha256: Sha256Digest
    prompt_tokens: PositiveInt
    output_tokens: NonNegativeInt
    output: str
    finish: Literal["stop", "length", "error"]
    parse: Literal["parsed", "unparsed", "not_applicable"]
    correct: bool | None
    fields: tuple[EvalFieldResult, ...] = ()
    error_code: NonBlank | None = None

    @model_validator(mode="after")
    def check_outcome(self) -> Self:
        if self.finish == "error":
            if self.error_code is None or self.correct is not None:
                raise ValueError("A failed case needs an error code and cannot be scored")
        elif self.error_code is not None or self.correct is None:
            raise ValueError("A generated case needs a score and cannot have an error code")
        if self.finish != "stop" or self.kind == "text":
            if self.parse != "not_applicable":
                raise ValueError("Parsing applies only to completed structured outputs")
        elif self.parse == "not_applicable":
            raise ValueError("Completed structured outputs need a parse result")
        if (self.finish == "length" or self.parse == "unparsed") and self.correct is not False:
            raise ValueError("Truncated or unparsed outputs cannot be correct")
        if self.fields and (self.kind != "json" or self.parse != "parsed"):
            raise ValueError("Field results require a parsed JSON object")
        if len({result.field for result in self.fields}) != len(self.fields):
            raise ValueError("Field results must be unique")
        if self.correct and any(not result.correct for result in self.fields):
            raise ValueError("A correct output cannot have an incorrect field")
        return self


class EvalCounts(_Contract):
    """Unparsed and truncated are subsets of incorrect. Failed cases have no score."""

    total: NonNegativeInt
    correct: NonNegativeInt
    incorrect: NonNegativeInt
    unparsed: NonNegativeInt
    truncated: NonNegativeInt
    failed: NonNegativeInt

    @classmethod
    def from_results(cls, results: Iterable[EvalCaseResult]) -> Self:
        total = correct = incorrect = unparsed = truncated = failed = 0
        for result in results:
            total += 1
            correct += result.correct is True
            incorrect += result.correct is False
            unparsed += result.parse == "unparsed"
            truncated += result.finish == "length"
            failed += result.finish == "error"
        return cls(total=total, correct=correct, incorrect=incorrect, unparsed=unparsed,
                   truncated=truncated, failed=failed)

    @model_validator(mode="after")
    def check_counts(self) -> Self:
        if self.total != self.correct + self.incorrect + self.failed:
            raise ValueError("Correct, incorrect and failed must add up to the total")
        if self.unparsed + self.truncated > self.incorrect:
            raise ValueError("Unparsed and truncated cases must be included in incorrect")
        return self


class EvalMetrics(_Contract):
    overall: EvalCounts
    json_cases: EvalCounts
    tool_call: EvalCounts
    text: EvalCounts

    @classmethod
    def from_results(cls, results: tuple[EvalCaseResult, ...]) -> Self:
        return cls(
            overall=EvalCounts.from_results(results),
            json_cases=EvalCounts.from_results(result for result in results if result.kind == "json"),
            tool_call=EvalCounts.from_results(result for result in results if result.kind == "tool_call"),
            text=EvalCounts.from_results(result for result in results if result.kind == "text"),
        )

    def for_kind(self, kind: CaseKind) -> EvalCounts:
        if kind == "json":
            return self.json_cases
        return self.tool_call if kind == "tool_call" else self.text


class EvalReport(_Contract):
    """The scored outputs. Validate against the pinned suite before publishing."""

    schema_version: Literal[1] = 1
    kind: Literal["eval_report"]
    run_id: NonBlank
    attempt_id: NonBlank
    request: EvalRequest
    protocol: EvalProtocol
    protocol_sha256: Sha256Digest
    model: Annotated[EvalBaseModel | EvalAdapterModel, Field(discriminator="kind")]
    runtime: RuntimeFingerprint
    results: Annotated[tuple[EvalCaseResult, ...], Field(min_length=1)]
    metrics: EvalMetrics
    # Base targets have no training data to check. An adapter report must include the count.
    overlap: NonNegativeInt | None

    @model_validator(mode="after")
    def check_report(self) -> Self:
        if self.protocol_sha256 != self.protocol.fingerprint():
            raise ValueError("Protocol fingerprint does not match its settings")
        if (self.request.suite != self.protocol.suite or self.request.max_new_tokens != self.protocol.max_new_tokens
                or self.runtime.runtime_id != self.protocol.runtime_id):
            raise ValueError("The request, protocol and runtime must agree")
        if self.model.kind != self.request.target.kind or self.model.base_model != self.protocol.base_model:
            raise ValueError("The evaluated model must match the request and protocol")
        if isinstance(self.model, EvalAdapterModel):
            if (not isinstance(self.request.target, EvalAdapterTarget)
                    or self.model.run_id != self.request.target.run_id or self.model.recipe != self.protocol.recipe):
                raise ValueError("The adapter lineage must match the request and protocol")
            if self.overlap is None or self.overlap > len(self.results):
                raise ValueError("An adapter report needs an overlap count bounded by the suite size")
        else:
            target = self.request.target
            if (not isinstance(target, EvalBaseTarget) or target.recipe != self.protocol.recipe
                    or (target.quantization is not None and target.quantization != self.protocol.quantization)):
                raise ValueError("The base recipe and quantization must match the request")
            if self.overlap is not None:
                raise ValueError("A base report cannot count training overlap")
        if len({result.row_id for result in self.results}) != len(self.results):
            raise ValueError("Each evaluated row must appear exactly once")
        if self.metrics != EvalMetrics.from_results(self.results):
            raise ValueError("Report metrics must match the case results")
        return self


class EvalCountDelta(_Contract):
    kind: CaseKind | Literal["overall"]
    base: EvalCounts
    tuned: EvalCounts
    delta_correct: int


class EvalRowChange(_Contract):
    row_id: NonBlank
    kind: CaseKind
    change: Literal["fixed", "regressed", "still_correct", "still_wrong"]


class ComparableEval(_Contract):
    comparable: Literal[True] = True
    counts: tuple[EvalCountDelta, ...]
    rows: tuple[EvalRowChange, ...]


class IncomparableEval(_Contract):
    comparable: Literal[False] = False
    reasons: Annotated[tuple[NonBlank, ...], Field(min_length=1)]


EvalComparison = Annotated[ComparableEval | IncomparableEval, Field(discriminator="comparable")]
