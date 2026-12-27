"""Versioned data shared by SFT requests, training workers, jobs, and run views."""

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from hashlib import sha256
from types import MappingProxyType
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    Field,
    FiniteFloat,
    NonNegativeFloat,
    NonNegativeInt,
    PlainSerializer,
    PositiveFloat,
    PositiveInt,
    StringConstraints,
    ValidationError,
    model_validator,
)
from pydantic_core import PydanticCustomError

from .dataset_contracts import ArtifactRef, JsonValue, NonBlank, Sha256Digest, _Contract

GitRevision = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
Quantization = Literal["none", "4bit"]
LossTarget = Literal["assistant_only"]
Precision = Literal["bf16", "fp16"]
RunKind = Literal["cpu_test", "sft", "eval"]
RunState = Literal[
    "queued",
    "validating",
    "running",
    "finalizing",
    "succeeded",
    "failed",
    "cancelled",
    "interrupted",
]
TERMINAL_STATES: frozenset[RunState] = frozenset({"succeeded", "failed", "cancelled"})
ALLOWED_TRANSITIONS: Mapping[RunState | None, frozenset[RunState]] = {
    None: frozenset({"queued"}),
    "queued": frozenset({"validating", "failed", "cancelled"}),
    "validating": frozenset({"running", "failed", "cancelled", "interrupted"}),
    "running": frozenset({"finalizing", "failed", "cancelled", "interrupted"}),
    "finalizing": frozenset({"succeeded", "failed", "cancelled", "interrupted"}),
    "interrupted": frozenset({"queued", "failed", "cancelled"}),
    "succeeded": frozenset(),
    "failed": frozenset(),
    "cancelled": frozenset(),
}


def _canonical_sha256(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(text.encode("utf-8")).hexdigest()


def _relative_path(value: str) -> str:
    parts = value.split("/")
    if "\\" in value or value.startswith("/") or any(p in ("", ".", "..") for p in parts):
        raise ValueError("Artifact file paths must be relative POSIX paths without '.' or '..'")
    return value


ArtifactPath = Annotated[str, AfterValidator(_relative_path)]


# ==================== References ====================


class DatasetVersionRef(_Contract):
    """An exact committed dataset version, pinned by its manifest bytes."""

    dataset_id: NonBlank
    version_id: NonBlank
    manifest: ArtifactRef


class BaseModelRef(_Contract):
    """A model repository pinned to an immutable commit, never a branch or tag."""

    repo_id: NonBlank
    revision: GitRevision


class RecipeRef(_Contract):
    recipe_id: NonBlank
    recipe_version: PositiveInt


class RuntimeFingerprint(_Contract):
    """The software and hardware that actually executed a step."""

    runtime_id: NonBlank
    packages: Annotated[dict[NonBlank, NonBlank], Field(min_length=1)]
    cuda_version: NonBlank | None = None
    driver_version: NonBlank | None = None
    gpu_name: NonBlank | None = None
    gpu_memory_mib: PositiveInt | None = None
    image_digest: Sha256Digest | None = None


class ArtifactFile(_Contract):
    path: ArtifactPath
    artifact: ArtifactRef


def _check_unique_paths(files: tuple[ArtifactFile, ...]) -> set[str]:
    paths = [f.path for f in files]
    if len(set(paths)) != len(paths):
        raise ValueError("Artifact file paths must be unique")
    return set(paths)


# ==================== Settings and recipes ====================


class _TrainingLength(_Contract):
    epochs: PositiveInt | None = None
    max_steps: PositiveInt | None = None


class SftSettings(_TrainingLength):
    """Every SFT setting with a concrete value. Exactly one of epochs or max_steps is set."""

    learning_rate: PositiveFloat
    per_device_batch_size: PositiveInt
    gradient_accumulation_steps: PositiveInt
    warmup_steps: NonNegativeInt
    lora_r: PositiveInt
    lora_alpha: PositiveInt
    lora_dropout: Annotated[float, Field(ge=0, lt=1)]
    quantization: Quantization
    max_seq_length: PositiveInt
    seed: NonNegativeInt
    loss_target: LossTarget
    packing: bool
    eval_every_steps: PositiveInt | None = None
    save_every_steps: PositiveInt
    keep_checkpoints: PositiveInt

    @model_validator(mode="after")
    def check_training_length(self) -> Self:
        if (self.epochs is None) == (self.max_steps is None):
            raise ValueError("Exactly one of epochs or max_steps must be set")
        return self


SETTING_FIELDS: tuple[str, ...] = tuple(SftSettings.model_fields)


class SftSettingsRequest(_Contract):
    """Requested settings. A missing or null field means: use the recipe default."""

    epochs: PositiveInt | None = None
    max_steps: PositiveInt | None = None
    learning_rate: PositiveFloat | None = None
    per_device_batch_size: PositiveInt | None = None
    gradient_accumulation_steps: PositiveInt | None = None
    warmup_steps: NonNegativeInt | None = None
    lora_r: PositiveInt | None = None
    lora_alpha: PositiveInt | None = None
    lora_dropout: Annotated[float, Field(ge=0, lt=1)] | None = None
    quantization: Quantization | None = None
    max_seq_length: PositiveInt | None = None
    seed: NonNegativeInt | None = None
    loss_target: LossTarget | None = None
    packing: bool | None = None
    eval_every_steps: PositiveInt | None = None
    save_every_steps: PositiveInt | None = None
    keep_checkpoints: PositiveInt | None = None


# Names that the renderer sets itself, or that would replace a template, tokenizer, or
# special token the recipe already pins. These match transformers' apply_chat_template.
RESERVED_TEMPLATE_ARGUMENTS = frozenset({
    "self", "conversation", "conversations", "messages", "tools", "documents", "chat_template",
    "add_generation_prompt", "continue_final_message", "tokenize", "padding", "truncation",
    "max_length", "return_tensors", "return_dict", "return_assistant_tokens_mask", "tokenizer_kwargs",
    "bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token",
    "additional_special_tokens",
})


def _template_argument(name: str) -> str:
    if name in RESERVED_TEMPLATE_ARGUMENTS:
        raise PydanticCustomError(
            "reserved_template_argument", "{name} cannot be a chat template argument", {"name": name},
        )
    return name


TemplateArgument = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$"), AfterValidator(_template_argument),
]
TemplateValue = str | bool | int | FiniteFloat


class FrozenMapping(Mapping[str, Any]):
    """A read-only mapping that keeps its data in a separate dictionary.

    Frozen models only block reassigning a field. A plain dict inside one could be edited
    after its fingerprint was computed. This is not a dict subclass, because dict's own
    methods could still edit it. Data is set in __new__, so calling __init__ again has no
    effect.
    """

    __slots__ = ("_data",)
    _data: Mapping[str, Any]

    def __new__(cls, data: Mapping[str, Any] = MappingProxyType({})) -> Self:
        self = super().__new__(cls)
        object.__setattr__(self, "_data", MappingProxyType(dict(data)))
        return self

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("This mapping is read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("This mapping is read-only")

    def __hash__(self) -> int:
        return hash(frozenset(self.items()))

    def __repr__(self) -> str:
        return f"{type(self).__name__}({dict(self)!r})"

    def __reduce__(self) -> tuple[Any, ...]:
        # A mappingproxy cannot be copied or pickled, so rebuild from a plain dict.
        return type(self), (dict(self),)


def _thaw(value: Any) -> Any:
    return dict(value) if isinstance(value, FrozenMapping) else value


# Validated and serialized as a JSON object, and read-only in between.
TemplateArguments = Annotated[
    dict[TemplateArgument, TemplateValue],
    BeforeValidator(_thaw),
    AfterValidator(FrozenMapping),
    PlainSerializer(_thaw, return_type=dict[str, TemplateValue]),
]


class ModelRecipe(_Contract):
    """A tested combination of model, tokenizer, template, runtime, and limits.

    Recipes ship with ModelForge as data. They are not user input.
    """

    schema_version: Annotated[int, Field(ge=1, le=1)]
    recipe_id: NonBlank
    recipe_version: PositiveInt
    status: Literal["verified", "unverified"]
    display_name: NonBlank
    base_model: BaseModelRef
    tokenizer_revision: GitRevision
    chat_template_sha256: Sha256Digest
    chat_template_kwargs: TemplateArguments = Field(default_factory=FrozenMapping)
    supports_system_role: bool
    supports_tools: bool
    supports_packing: bool
    lora_target_modules: Annotated[tuple[NonBlank, ...], Field(min_length=1)]
    allowed_quantization: Annotated[tuple[Quantization, ...], Field(min_length=1)]
    max_seq_length_limit: PositiveInt
    runtime_id: NonBlank
    defaults: SftSettings
    local_worker_sha256: Sha256Digest | None = Field(default=None, exclude_if=lambda value: value is None)
    tool_format: Literal["qwen_json"] | None = Field(default=None, exclude_if=lambda value: value is None)
    engine_id: Literal["unsloth", "hf_trl", "tabular_ml", "pytorch_sandbox", "axolotl", "verl"] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    supported_methods: tuple[
        Literal["sft", "dpo", "orpo", "kto", "simpo", "grpo", "classical_ml", "custom_script"], ...
    ] | None = Field(default=None, exclude_if=lambda value: value is None)
    dense_merge_base: BaseModelRef | None = Field(default=None, exclude_if=lambda value: value is None)

    @property
    def ref(self) -> RecipeRef:
        return RecipeRef(recipe_id=self.recipe_id, recipe_version=self.recipe_version)

    @model_validator(mode="after")
    def check_defaults_fit(self) -> Self:
        if self.local_worker_sha256 is not None and (
            not self.recipe_id.startswith("local-hf-") or self.status != "verified"
        ):
            raise ValueError("Only a verified local recipe can pin a worker")
        if self.recipe_id.startswith("local-hf-") and self.status == "verified" and self.local_worker_sha256 is None:
            raise ValueError("A verified local recipe needs a worker pin")
        if len(set(self.allowed_quantization)) != len(self.allowed_quantization):
            raise ValueError("Allowed quantization values must be unique")
        if self.defaults.quantization not in self.allowed_quantization:
            raise ValueError("The default quantization must be allowed by the recipe")
        if self.defaults.max_seq_length > self.max_seq_length_limit:
            raise ValueError("The default sequence length exceeds the recipe limit")
        if self.defaults.packing and not self.supports_packing:
            raise ValueError("The recipe cannot default to packing it does not support")
        return self


# ==================== Requests and resolution ====================


class SftRequest(_Contract):
    """What a user or client asked for. Unknown fields are rejected."""

    schema_version: Annotated[int, Field(ge=1, le=1)]
    method: Literal["sft_lora"]
    recipe: RecipeRef
    train_dataset: DatasetVersionRef
    validation_dataset: DatasetVersionRef | None = None
    settings: SftSettingsRequest = SftSettingsRequest()
    output_label: NonBlank | None = None
    acknowledge_unverified_recipe: bool = False

    @model_validator(mode="after")
    def check_datasets(self) -> Self:
        if self.validation_dataset is not None and (
            self.validation_dataset.version_id == self.train_dataset.version_id
            and self.validation_dataset.dataset_id == self.train_dataset.dataset_id
        ):
            raise PydanticCustomError(
                "validation_overlaps_training",
                "The validation dataset must be a different version from the training dataset",
            )
        return self


ResolutionSource = Literal["requested", "recipe_default", "not_applicable", "hardware"]


class SettingResolution(_Contract):
    field: NonBlank
    source: ResolutionSource
    requested: JsonValue = None
    resolved: JsonValue = None


class ResolvedSftConfig(_Contract):
    """The exact configuration a worker must apply, with the origin of each value."""

    schema_version: Annotated[int, Field(ge=1, le=1)]
    method: Literal["sft_lora"]
    request_sha256: Sha256Digest
    recipe: ModelRecipe
    train_dataset: DatasetVersionRef
    validation_dataset: DatasetVersionRef | None = None
    settings: SftSettings
    effective_batch_size: PositiveInt
    precision: Precision | None = None
    resolutions: tuple[SettingResolution, ...]
    config_sha256: Sha256Digest

    def fingerprint(self) -> str:
        """Hash of everything that changes training behavior.

        Resolution notes and the request hash are excluded, so an explicit value and the
        same value taken from the recipe default produce the same fingerprint. Empty chat
        template arguments are also excluded, so configs saved before that field stay valid.
        """
        payload = self.model_dump(mode="json", exclude={"config_sha256", "resolutions", "request_sha256"})
        if not payload["recipe"]["chat_template_kwargs"]:
            del payload["recipe"]["chat_template_kwargs"]
        return _canonical_sha256(payload)

    @model_validator(mode="after")
    def check_consistency(self) -> Self:
        s, recipe = self.settings, self.recipe
        if self.effective_batch_size != s.per_device_batch_size * s.gradient_accumulation_steps:
            raise ValueError("Effective batch size must equal batch size times accumulation steps")
        if s.quantization not in recipe.allowed_quantization:
            raise ValueError("Resolved quantization is not allowed by the recipe")
        if s.max_seq_length > recipe.max_seq_length_limit:
            raise ValueError("Resolved sequence length exceeds the recipe limit")
        if s.packing and not recipe.supports_packing:
            raise ValueError("Resolved packing is not supported by the recipe")
        if s.eval_every_steps is not None and self.validation_dataset is None:
            raise ValueError("Evaluation cadence requires a validation dataset")
        expected = list(SETTING_FIELDS) + (["precision"] if self.precision else [])
        if [r.field for r in self.resolutions] != expected:
            raise ValueError("Resolutions must list every setting once, in schema order")
        for resolution in self.resolutions:
            _check_resolution(resolution, self)
        if self.config_sha256 != self.fingerprint():
            raise ValueError("config_sha256 does not match the resolved configuration")
        return self


OPTIONAL_SETTINGS = frozenset({"epochs", "max_steps", "eval_every_steps"})


def _same(a: Any, b: Any) -> bool:
    return type(a) is type(b) and a == b


def _check_resolution(resolution: SettingResolution, config: ResolvedSftConfig) -> None:
    """Resolution notes are display data, so they are checked against applied values.

    The fingerprint deliberately excludes them, so this is their only integrity check.
    """
    name, source = resolution.field, resolution.source
    if name == "precision":
        applied, allowed = config.precision, {"hardware"}
    else:
        applied = getattr(config.settings, name)
        allowed = {"requested", "recipe_default"} | ({"not_applicable"} if name in OPTIONAL_SETTINGS else set())
    if source not in allowed:
        raise ValueError(f"{name} cannot be resolved from {source}")
    if not _same(resolution.resolved, applied):
        raise ValueError(f"The {name} resolution does not match the applied value")
    if source == "requested" and (applied is None or not _same(resolution.requested, applied)):
        raise ValueError(f"{name} needs a non-null requested value matching the applied value")
    if source == "recipe_default":
        if resolution.requested is not None:
            raise ValueError(f"{name} was requested, so it cannot come from the recipe default")
        if not _same(applied, getattr(config.recipe.defaults, name)):
            raise ValueError(f"{name} does not match the recipe default")
    if source == "not_applicable" and (applied is not None or resolution.requested is not None):
        raise ValueError(f"{name} is not applicable, so it cannot have a requested or applied value")
    if source == "hardware" and resolution.requested is not None:
        raise ValueError(f"{name} is chosen by hardware and cannot be requested")


# Events and API errors list at most this many issues, next to the full count.
MAX_LISTED_ISSUES = 50

DatasetSplit = Literal["train", "validation", "evaluation"]
RowIssueReason = Literal[
    "tools_unsupported",
    "system_role_unsupported",
    "template_error",
    "prefix_unstable",
    "span_mismatch",
    "content_not_rendered",
    "too_long",
    "no_supervised_tokens",
]


class IssueRow(_Contract):
    """The dataset row an issue is about. Never carries the row's content."""

    split: DatasetSplit
    row_id: NonBlank
    reason: RowIssueReason


class ConfigIssue(_Contract):
    code: Literal[
        "unknown_setting",
        "unsupported_setting",
        "invalid_value",
        "recipe_not_found",
        "recipe_version_mismatch",
        "unverified_recipe_not_acknowledged",
        "dataset_incompatible",
    ]
    message: NonBlank
    field_path: tuple[str | NonNegativeInt, ...] = ()
    row: IssueRow | None = None

    @model_validator(mode="after")
    def check_row(self) -> Self:
        if self.row is not None and self.code != "dataset_incompatible":
            raise ValueError("Only a dataset_incompatible issue can name a row")
        return self


class SftConfigError(ValueError):
    """A request that cannot be resolved. Carries every issue found, not just the first."""

    def __init__(self, issues: Sequence[ConfigIssue]):
        self.issues = tuple(issues)
        super().__init__("; ".join(issue.message for issue in self.issues))


def schema_issue(error: Mapping[str, Any], path: Iterable[str | int]) -> ConfigIssue:
    """Translate one Pydantic error at this request path into a stable issue code."""
    path = tuple(path)
    if error["type"] == "extra_forbidden":
        name = ".".join(str(part) for part in path)
        return ConfigIssue(code="unknown_setting", message=f"Unknown setting: {name}", field_path=path)
    return ConfigIssue(code="invalid_value", message=error["msg"], field_path=path)


def parse_sft_request(raw: str | bytes) -> SftRequest:
    """Parse request JSON, translating schema errors into stable issue codes."""
    try:
        return SftRequest.model_validate_json(raw)
    except ValidationError as exc:
        raise SftConfigError([schema_issue(error, error["loc"]) for error in exc.errors()]) from exc


def resolve_sft_request(request: SftRequest, recipes: Mapping[str, ModelRecipe]) -> ResolvedSftConfig:
    """Fill defaults from the recipe and reject anything the recipe cannot honor.

    Values are never clamped or silently changed. Hardware-dependent precision stays
    unset until worker preflight; see `finalize_precision`.
    """
    recipe = recipes.get(request.recipe.recipe_id)
    if recipe is None:
        raise SftConfigError([ConfigIssue(
            code="recipe_not_found",
            message=f"Recipe {request.recipe.recipe_id} is not available",
            field_path=("recipe", "recipe_id"),
        )])
    if recipe.recipe_version != request.recipe.recipe_version:
        raise SftConfigError([ConfigIssue(
            code="recipe_version_mismatch",
            message=(
                f"Recipe {recipe.recipe_id} is at version {recipe.recipe_version}, "
                f"not {request.recipe.recipe_version}"
            ),
            field_path=("recipe", "recipe_version"),
        )])

    issues: list[ConfigIssue] = []
    if recipe.status == "unverified" and not request.acknowledge_unverified_recipe:
        issues.append(ConfigIssue(
            code="unverified_recipe_not_acknowledged",
            message="This recipe has not been verified; acknowledge it to continue",
            field_path=("acknowledge_unverified_recipe",),
        ))

    asked, defaults = request.settings, recipe.defaults
    values: dict[str, Any] = {}
    resolutions: list[SettingResolution] = []

    def take(name: str, source: ResolutionSource | None = None, value: Any = None) -> None:
        requested = getattr(asked, name)
        if source is None:
            source = "requested" if requested is not None else "recipe_default"
            value = requested if requested is not None else getattr(defaults, name)
        values[name] = value
        resolutions.append(SettingResolution(
            field=name, source=source, requested=requested, resolved=value,
        ))

    def issue(code: str, name: str, message: str) -> None:
        issues.append(ConfigIssue(code=code, message=message, field_path=("settings", name)))

    for name in SETTING_FIELDS:
        if name in ("epochs", "max_steps"):
            if asked.epochs is not None and asked.max_steps is not None:
                if name == "max_steps":
                    issue("invalid_value", name, "Set epochs or max_steps, not both")
                take(name, "requested", getattr(asked, name))
            elif asked.epochs is not None or asked.max_steps is not None:
                chosen = getattr(asked, name)
                take(name, "requested" if chosen is not None else "not_applicable", chosen)
            else:
                take(name)
        elif name == "eval_every_steps":
            if request.validation_dataset is None:
                if asked.eval_every_steps is not None:
                    issue("invalid_value", name, "Evaluation cadence requires a validation dataset")
                take(name, "not_applicable", None)
            else:
                take(name)
        else:
            take(name)

    if values["quantization"] not in recipe.allowed_quantization:
        issue("unsupported_setting", "quantization",
              f"Quantization {values['quantization']} is not supported by {recipe.recipe_id}")
    if values["max_seq_length"] > recipe.max_seq_length_limit:
        issue("unsupported_setting", "max_seq_length",
              f"Sequence length is limited to {recipe.max_seq_length_limit} for {recipe.recipe_id}")
    if values["packing"] and not recipe.supports_packing:
        issue("unsupported_setting", "packing",
              f"Packing has not been verified with loss masking for {recipe.recipe_id}")
    if issues:
        raise SftConfigError(issues)

    settings = SftSettings.model_validate(values)
    draft: dict[str, Any] = dict(
        schema_version=1,
        method=request.method,
        request_sha256=_canonical_sha256(request.model_dump(mode="json")),
        recipe=recipe,
        train_dataset=request.train_dataset,
        validation_dataset=request.validation_dataset,
        settings=settings,
        effective_batch_size=settings.per_device_batch_size * settings.gradient_accumulation_steps,
        precision=None,
        resolutions=tuple(resolutions),
    )
    return _with_fingerprint(draft)


def finalize_precision(config: ResolvedSftConfig, precision: Precision) -> ResolvedSftConfig:
    """Record the precision chosen by worker preflight. This changes the fingerprint."""
    if config.precision is not None:
        raise ValueError("Precision has already been resolved")
    draft = dict(config)
    draft["precision"] = precision
    draft["resolutions"] = config.resolutions + (SettingResolution(
        field="precision", source="hardware", resolved=precision,
    ),)
    del draft["config_sha256"]
    return _with_fingerprint(draft)


def _with_fingerprint(draft: dict[str, Any]) -> ResolvedSftConfig:
    unsigned = ResolvedSftConfig.model_construct(**draft, config_sha256="0" * 64)
    return ResolvedSftConfig.model_validate({**draft, "config_sha256": unsigned.fingerprint()})


# ==================== Run states and events ====================


def check_transition(from_state: RunState | None, to_state: RunState) -> None:
    """Raise `invalid_transition` unless the run may move between these states."""
    if to_state not in ALLOWED_TRANSITIONS[from_state]:
        raise PydanticCustomError(
            "invalid_transition",
            "A run cannot move from {from_state} to {to_state}",
            {"from_state": str(from_state), "to_state": to_state},
        )


ConnectionHealth = Literal["connected", "stale", "disconnected"]


class WorkerContact(_Contract):
    """Worker connectivity, tracked separately from run state."""

    worker_id: NonBlank
    health: ConnectionHealth
    last_contact_at: AwareDatetime


class WorkerIssue(_Contract):
    """Why a worker cannot run a recipe. The message says how to fix it."""

    code: Literal[
        "unsupported_platform",
        "compiler_missing",
        "python_headers_missing",
        "driver_unavailable",
        "driver_too_old",
        "gpu_unavailable",
        "gpu_busy",
        "runtime_mismatch",
    ]
    message: NonBlank


class RunError(_Contract):
    code: Literal[
        "config_invalid",
        "dataset_unavailable",
        "dataset_checksum_mismatch",
        "dataset_incompatible",
        "worker_incompatible",
        "base_model_unavailable",
        "settings_not_applied",
        "checkpoint_invalid",
        "checkpoint_incompatible",
        "non_finite_loss",
        "out_of_memory",
        "worker_disconnected",
        "runtime_error",
        "artifact_invalid",
        "cancelled_by_user",
    ]
    message: NonBlank
    retryable: bool


class StateChanged(_Contract):
    type: Literal["state_changed"]
    from_state: RunState | None
    to_state: RunState
    error: RunError | None = None

    @model_validator(mode="after")
    def check_change(self) -> Self:
        check_transition(self.from_state, self.to_state)
        needs_error = self.to_state in ("failed", "interrupted")
        allows_error = needs_error or self.to_state == "cancelled"
        if needs_error and self.error is None:
            raise ValueError(f"A transition to {self.to_state} needs an error")
        if self.error is not None and not allows_error:
            raise ValueError(f"A transition to {self.to_state} cannot carry an error")
        return self


class PreflightCompleted(_Contract):
    """The outcome of an attempt's preflight. The stored report lists every issue."""

    type: Literal["preflight_completed"]
    passed: bool
    worker_issues: tuple[WorkerIssue, ...] = ()
    dataset_issues: Annotated[tuple[ConfigIssue, ...], Field(max_length=MAX_LISTED_ISSUES)] = ()
    total_dataset_issues: NonNegativeInt = 0
    report: ArtifactRef

    @model_validator(mode="after")
    def check_outcome(self) -> Self:
        if any(issue.code != "dataset_incompatible" for issue in self.dataset_issues):
            raise ValueError("Preflight dataset issues must be dataset_incompatible")
        if len(self.dataset_issues) != min(self.total_dataset_issues, MAX_LISTED_ISSUES):
            raise ValueError(f"List every dataset issue, up to the first {MAX_LISTED_ISSUES}")
        if self.passed == bool(self.worker_issues or self.total_dataset_issues):
            raise ValueError("Preflight passes exactly when there are no issues")
        return self


class AttemptPinned(_Contract):
    """The config, runtime, and starting point an attempt saved before training."""

    type: Literal["attempt_pinned"]
    config_sha256: Sha256Digest
    runtime_id: NonBlank
    start_checkpoint_id: NonBlank | None = None
    start_step: NonNegativeInt = 0

    @model_validator(mode="after")
    def check_start(self) -> Self:
        if (self.start_checkpoint_id is None) != (self.start_step == 0):
            raise ValueError("An attempt starts at step 0 exactly when it has no starting checkpoint")
        return self


class MetricPoint(_Contract):
    type: Literal["metric"]
    step: NonNegativeInt
    epoch: NonNegativeFloat
    loss: NonNegativeFloat | None = None
    eval_loss: NonNegativeFloat | None = None
    learning_rate: NonNegativeFloat | None = None
    grad_norm: NonNegativeFloat | None = None
    supervised_tokens: NonNegativeInt | None = None
    peak_vram_mib: PositiveInt | None = None

    @model_validator(mode="after")
    def require_measurement(self) -> Self:
        measured = ("loss", "eval_loss", "learning_rate", "grad_norm", "supervised_tokens", "peak_vram_mib")
        if all(getattr(self, name) is None for name in measured):
            raise ValueError("A metric event needs at least one measurement")
        return self


class LogLine(_Contract):
    type: Literal["log"]
    stream: Literal["stdout", "stderr", "system"]
    text: str


class CheckpointSaved(_Contract):
    type: Literal["checkpoint_saved"]
    checkpoint_id: NonBlank
    global_step: PositiveInt
    manifest: ArtifactRef


class ArtifactReady(_Contract):
    type: Literal["artifact_ready"]
    artifact_id: NonBlank
    manifest: ArtifactRef


class EvalProgress(_Contract):
    type: Literal["eval_progress"]
    done: NonNegativeInt
    total: PositiveInt

    @model_validator(mode="after")
    def check_progress(self) -> Self:
        if self.done > self.total:
            raise ValueError("Evaluation progress cannot exceed the number of cases")
        return self


EventPayload = Annotated[
    StateChanged | PreflightCompleted | AttemptPinned | MetricPoint | LogLine | CheckpointSaved | ArtifactReady | EvalProgress,
    Field(discriminator="type"),
]


class RunEvent(_Contract):
    """One persisted event. `sequence` starts at 1 and increases by 1 per run."""

    schema_version: Annotated[int, Field(ge=1, le=1)]
    run_id: NonBlank
    attempt_id: NonBlank
    sequence: PositiveInt
    at: AwareDatetime
    payload: EventPayload


class RunEventSequenceError(ValueError):
    def __init__(self, code: str, index: int, message: str):
        self.code, self.index = code, index
        super().__init__(f"Event {index}: {message}")


PAYLOAD_STATES: Mapping[str, frozenset[RunState]] = {
    "preflight_completed": frozenset({"validating"}),
    "attempt_pinned": frozenset({"validating"}),
    "metric": frozenset({"running", "finalizing"}),
    "eval_progress": frozenset({"running"}),
    "checkpoint_saved": frozenset({"running", "finalizing"}),
    "artifact_ready": frozenset({"finalizing"}),
}


# Payloads an attempt can report once, and the error code for a repeat.
_ONCE_PER_ATTEMPT: Mapping[str, str] = {
    "preflight_completed": "duplicate_preflight",
    "attempt_pinned": "duplicate_pin",
    "artifact_ready": "duplicate_artifact",
}


def validate_run_events(events: Sequence[RunEvent], *, run_kind: RunKind | None = None) -> RunState | None:
    """Check an ordered event log and return the run's current state.

    A new attempt may start only when an interrupted run is queued again, and its ID must
    never have been used by the run before. Payloads are accepted only in the states that
    can produce them, and some only once per attempt. A run succeeds only after its current attempt has
    announced a ready artifact while finalizing. Supply the persisted run kind for evaluation progress.
    """
    state: RunState | None = None
    attempt: str | None = None
    used_attempts: set[str] = set()
    reported: set[str] = set()
    for index, event in enumerate(events):
        if event.run_id != events[0].run_id:
            raise RunEventSequenceError("run_id_mismatch", index, "Events belong to different runs")
        if event.sequence != index + 1:
            raise RunEventSequenceError("sequence_gap", index, "Sequence numbers must be 1, 2, 3, ...")
        if state in TERMINAL_STATES:
            raise RunEventSequenceError("event_after_terminal", index, f"The run already {state}")
        change = event.payload if isinstance(event.payload, StateChanged) else None
        if state is None and change is None:
            raise RunEventSequenceError("invalid_transition", index, "The first event must queue the run")
        starts_attempt = change is not None and change.from_state in (None, "interrupted")
        if starts_attempt and change.to_state == "queued":
            if event.attempt_id in used_attempts:
                raise RunEventSequenceError(
                    "attempt_not_renewed", index, f"Attempt ID {event.attempt_id} was already used by this run"
                )
            attempt = event.attempt_id
            used_attempts.add(attempt)
            reported.clear()
        elif event.attempt_id != attempt:
            raise RunEventSequenceError("attempt_changed", index, "The attempt changed without requeueing")
        if isinstance(event.payload, EvalProgress) and run_kind != "eval":
            raise RunEventSequenceError("payload_not_allowed", index, "Only evaluation runs report case progress")
        allowed_states = PAYLOAD_STATES.get(event.payload.type)
        if allowed_states is not None and state not in allowed_states:
            raise RunEventSequenceError(
                "payload_not_allowed", index, f"A {event.payload.type} event cannot occur while {state}"
            )
        if event.payload.type in _ONCE_PER_ATTEMPT:
            if event.payload.type in reported:
                raise RunEventSequenceError(
                    _ONCE_PER_ATTEMPT[event.payload.type], index,
                    f"The attempt already has a {event.payload.type} event",
                )
            reported.add(event.payload.type)
        if change is not None:
            if change.from_state != state:
                raise RunEventSequenceError(
                    "invalid_transition", index, f"Expected a change from {state}, got {change.from_state}"
                )
            if change.to_state == "succeeded" and "artifact_ready" not in reported:
                raise RunEventSequenceError(
                    "success_without_artifact", index, "A run succeeds only after its attempt commits an artifact"
                )
            state = change.to_state
    return state


# ==================== Checkpoints and model artifacts ====================

ADAPTER_FILES = frozenset({"adapter_config.json", "adapter_model.safetensors"})
TRAINER_STATE_FILES = frozenset({"optimizer.pt", "scheduler.pt", "trainer_state.json"})


class CheckpointManifest(_Contract):
    """Files saved at one training step and the configuration they belong to."""

    schema_version: Annotated[int, Field(ge=1, le=1)]
    checkpoint_id: NonBlank
    run_id: NonBlank
    attempt_id: NonBlank
    global_step: PositiveInt
    epoch: NonNegativeFloat
    created_at: AwareDatetime
    kind: Literal["resumable", "weights_only"]
    config_sha256: Sha256Digest
    train_dataset: DatasetVersionRef
    runtime: RuntimeFingerprint
    files: Annotated[tuple[ArtifactFile, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def check_files(self) -> Self:
        paths = _check_unique_paths(self.files)
        if missing := ADAPTER_FILES - paths:
            raise ValueError(f"Checkpoint is missing adapter files: {sorted(missing)}")
        if self.kind == "resumable":
            required = TRAINER_STATE_FILES | {"rng_state.pth"}
            missing = required - paths
            if missing:
                raise ValueError(f"A resumable checkpoint is missing: {sorted(missing)}")
        return self


def same_runtime(a: RuntimeFingerprint, b: RuntimeFingerprint) -> bool:
    """Whether two runtimes can share optimizer, scheduler, and RNG state.

    GPU model and driver may differ; bitwise reproduction across hardware is not promised.
    """
    digests_match = a.image_digest is None or b.image_digest is None or a.image_digest == b.image_digest
    return a.runtime_id == b.runtime_id and a.packages == b.packages and digests_match


def can_resume(checkpoint: CheckpointManifest, config: ResolvedSftConfig, worker: RuntimeFingerprint) -> bool:
    """Resume only an exact match. Anything else is a new run from the adapter weights.

    The config must still match its own fingerprint, so one edited after validation is refused.
    The checkpoint must match the finalized config and training dataset.
    Its runtime must satisfy the recipe's runtime ID and match the worker's runtime.
    """
    return (
        checkpoint.kind == "resumable"
        and config.precision is not None
        and config.config_sha256 == config.fingerprint()
        and checkpoint.config_sha256 == config.config_sha256
        and checkpoint.train_dataset == config.train_dataset
        and checkpoint.runtime.runtime_id == config.recipe.runtime_id
        and same_runtime(checkpoint.runtime, worker)
    )


class TrainingMetrics(_Contract):
    global_steps: PositiveInt
    supervised_tokens: PositiveInt
    final_train_loss: NonNegativeFloat
    final_eval_loss: NonNegativeFloat | None = None
    peak_vram_mib: PositiveInt | None = None


class ReloadVerification(_Contract):
    """Evidence that the saved files load cleanly and generate before the artifact is ready."""

    verified_at: AwareDatetime
    method: Literal["clean_reload_generate"]
    passed: Literal[True]
    prompt_sha256: Sha256Digest
    output_sha256: Sha256Digest


def check_model_files(files: tuple[ArtifactFile, ...]) -> None:
    """Require a complete adapter without any training state."""
    paths = _check_unique_paths(files)
    if missing := ADAPTER_FILES - paths:
        raise ValueError(f"Adapter artifact is missing: {sorted(missing)}")
    for path in paths:
        *directories, name = path.split("/")
        nested_checkpoint = any(part.startswith("checkpoint-") for part in directories)
        if nested_checkpoint or name in TRAINER_STATE_FILES or name.startswith("rng_state"):
            raise ValueError(f"Training state does not belong in a model artifact: {path}")


class ModelArtifactManifest(_Contract):
    """A ready LoRA adapter, everything needed to load it, and how it was produced."""

    schema_version: Annotated[int, Field(ge=1, le=1)]
    artifact_id: NonBlank
    kind: Literal["lora_adapter"]
    run_id: NonBlank
    attempt_id: NonBlank
    created_at: AwareDatetime
    resolved_config: ResolvedSftConfig
    runtime: RuntimeFingerprint
    metrics: TrainingMetrics
    verification: ReloadVerification
    files: Annotated[tuple[ArtifactFile, ...], Field(min_length=1)]

    @property
    def base_model(self) -> BaseModelRef:
        return self.resolved_config.recipe.base_model

    @model_validator(mode="after")
    def check_artifact(self) -> Self:
        check_model_files(self.files)
        if self.resolved_config.precision is None:
            raise ValueError("A trained artifact needs a resolved precision")
        if (self.resolved_config.validation_dataset is None) != (self.metrics.final_eval_loss is None):
            raise ValueError("Final evaluation loss is required exactly when a validation dataset was used")
        if self.runtime.runtime_id != self.resolved_config.recipe.runtime_id:
            raise ValueError("The artifact was produced by a different runtime than the recipe requires")
        return self
