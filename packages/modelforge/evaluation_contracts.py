"""Versioned contracts for evaluating a pinned model on a pinned conversation suite."""

from collections.abc import Iterable
from typing import Annotated, Literal, Self

from pydantic import Field, NonNegativeInt, PositiveInt, ValidationInfo, field_validator, model_validator

from .dataset_contracts import ArtifactRef, AssistantMessage, Message, NonBlank, Sha256Digest, ToolDefinition, _Contract
from .training_contracts import (
    BaseModelRef,
    DatasetVersionRef,
    GitRevision,
    ModelArtifactManifest,
    ModelRecipe,
    Precision,
    Quantization,
    RecipeRef,
    RuntimeFingerprint,
    TemplateArguments,
    _canonical_sha256,
)

ScorerVersion = Literal[1, 2]
SCORER_VERSION: ScorerVersion = 2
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
    scorer_version: ScorerVersion = 1
    runtime_id: NonBlank
    tool_format: Literal["qwen_json"] | None = Field(default=None, exclude_if=lambda value: value is None)

    def fingerprint(self) -> str:
        return _canonical_sha256(self.model_dump(mode="json"))


class EvalBaseModel(_Contract):
    kind: Literal["base"]
    base_model: BaseModelRef
    recipe: RecipeRef
    recipe_default_quantization: Quantization

    @classmethod
    def from_recipe(cls, recipe: ModelRecipe) -> Self:
        return cls(kind="base", base_model=recipe.base_model, recipe=recipe.ref,
                   recipe_default_quantization=recipe.defaults.quantization)


class EvalAdapterModel(_Contract):
    """The identity and lineage read from the exact adapter manifest at submission."""

    kind: Literal["adapter"]
    run_id: NonBlank
    manifest: ArtifactRef
    base_model: BaseModelRef
    recipe: RecipeRef
    quantization: Quantization
    precision: Precision
    tokenizer_revision: GitRevision
    chat_template_sha256: Sha256Digest
    chat_template_kwargs: TemplateArguments

    @classmethod
    def from_manifest(cls, payload: bytes) -> Self:
        manifest = ModelArtifactManifest.model_validate_json(payload)
        config = manifest.resolved_config
        recipe = config.recipe
        assert config.precision is not None  # A validated model manifest always has a resolved precision.
        return cls(
            kind="adapter", run_id=manifest.run_id, manifest=ArtifactRef.from_bytes(payload),
            base_model=manifest.base_model, recipe=recipe.ref, quantization=config.settings.quantization,
            precision=config.precision, tokenizer_revision=recipe.tokenizer_revision,
            chat_template_sha256=recipe.chat_template_sha256, chat_template_kwargs=recipe.chat_template_kwargs,
        )


class ResolvedEvalConfig(_Contract):
    """Submission-time pins. A base target's precision can be filled in by preflight."""

    request: EvalRequest
    recipe: ModelRecipe
    model: Annotated[EvalBaseModel | EvalAdapterModel, Field(discriminator="kind")]
    quantization: Quantization
    precision: Precision | None
    overlap: NonNegativeInt | None
    case_count: PositiveInt
    # Submissions saved before scorer versioning must keep their original protocol on retry.
    scorer_version: ScorerVersion = 1

    def protocol(self, precision: Precision) -> EvalProtocol:
        if self.precision is not None and self.precision != precision:
            raise ValueError("The worker must use the evaluation's pinned precision")
        return EvalProtocol(
            suite=self.request.suite, recipe=self.recipe.ref, base_model=self.recipe.base_model,
            tokenizer_revision=self.recipe.tokenizer_revision, chat_template_sha256=self.recipe.chat_template_sha256,
            chat_template_kwargs=self.recipe.chat_template_kwargs, quantization=self.quantization,
            precision=precision, max_seq_length=self.recipe.max_seq_length_limit,
            max_new_tokens=self.request.max_new_tokens, scorer_version=self.scorer_version,
            runtime_id=self.recipe.runtime_id, tool_format=self.recipe.tool_format,
        )


class EvalCase(_Contract):
    row_id: NonBlank
    kind: CaseKind
    messages: Annotated[tuple[Message, ...], Field(min_length=1)]
    tools: tuple[ToolDefinition, ...] = ()
    expected: AssistantMessage


class EvalFieldResult(_Contract):
    field: str
    correct: bool


class EvalToolDiagnostics(_Contract):
    """Format and ordered call matches for a completed tool-call case."""

    format: Literal["exact", "other_known_format", "unparsed"]
    names_match: bool | None
    argument_names_match: bool | None
    relaxed_argument_values_match: bool | None

    @model_validator(mode="after")
    def check_matches(self) -> Self:
        matches = self.names_match, self.argument_names_match, self.relaxed_argument_values_match
        if any((value is None) != (self.format == "unparsed") for value in matches):
            raise ValueError("Tool match diagnostics require a recognized format")
        if self.relaxed_argument_values_match and not self.argument_names_match:
            raise ValueError("Matching argument values require matching argument names")
        return self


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
    tool_diagnostics: EvalToolDiagnostics | None = Field(default=None, exclude_if=lambda value: value is None)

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
        if (diagnostics := self.tool_diagnostics) is not None:
            if self.kind != "tool_call" or self.finish != "stop":
                raise ValueError("Tool diagnostics require a completed tool-call case")
            if (diagnostics.format == "exact") != (self.parse == "parsed"):
                raise ValueError("Tool diagnostics must agree with strict parsing")
            if self.correct and not (diagnostics.names_match and diagnostics.argument_names_match
                                     and diagnostics.relaxed_argument_values_match):
                raise ValueError("A correct call must match names and arguments")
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

    schema_version: Literal[1, 2] = 1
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
    # Only committed historical adapters can have an unknown count.
    overlap: NonNegativeInt | None

    @field_validator("overlap")
    @classmethod
    def require_new_overlap(cls, value: int | None, info: ValidationInfo) -> int | None:
        if (value is None and isinstance(info.data.get("model"), EvalAdapterModel)
                and info.context != "committed_artifact"):
            raise ValueError("A new adapter report needs an overlap count")
        return value

    @model_validator(mode="after")
    def check_report(self) -> Self:
        if self.schema_version != self.protocol.scorer_version:
            raise ValueError("The report version must match its scorer version")
        for result in self.results:
            needs_diagnostics = self.schema_version == 2 and result.kind == "tool_call" and result.finish == "stop"
            if needs_diagnostics != (result.tool_diagnostics is not None):
                raise ValueError("Tool diagnostics must be present only for completed v2 tool-call results")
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
            if (
                self.model.quantization != self.protocol.quantization
                or self.model.precision != self.protocol.precision
                or self.model.tokenizer_revision != self.protocol.tokenizer_revision
                or self.model.chat_template_sha256 != self.protocol.chat_template_sha256
                or _canonical_sha256(dict(self.model.chat_template_kwargs))
                != _canonical_sha256(dict(self.protocol.chat_template_kwargs))
            ):
                raise ValueError("The protocol must match the adapter's saved inference settings")
            if self.overlap is not None and self.overlap > len(self.results):
                raise ValueError("An adapter report needs an overlap count bounded by the suite size")
        else:
            target = self.request.target
            if not isinstance(target, EvalBaseTarget) or target.recipe != self.model.recipe:
                raise ValueError("The base recipe must match the request")
            quantization = target.quantization or self.model.recipe_default_quantization
            if self.model.recipe != self.protocol.recipe or quantization != self.protocol.quantization:
                raise ValueError("The protocol must match the base recipe and requested or default quantization")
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
    paired_total: NonNegativeInt
    paired_base_correct: NonNegativeInt
    paired_tuned_correct: NonNegativeInt
    paired_delta_correct: int


class EvalRowChange(_Contract):
    row_id: NonBlank
    kind: CaseKind
    change: Literal["fixed", "regressed", "still_correct", "still_wrong", "not_paired"]


class ComparableEval(_Contract):
    comparable: Literal[True] = True
    counts: tuple[EvalCountDelta, ...]
    rows: tuple[EvalRowChange, ...]
    tuned_overlap: NonNegativeInt | None = Field(
        default=None,
        description="Exact suite turns matching training or validation, as recorded in the adapter report. "
                    "Null means unknown. Not a guarantee against other contamination, and does not change the scores.",
    )


class IncomparableEval(_Contract):
    comparable: Literal[False] = False
    reasons: Annotated[tuple[NonBlank, ...], Field(min_length=1)]


EvalComparison = Annotated[ComparableEval | IncomparableEval, Field(discriminator="comparable")]
