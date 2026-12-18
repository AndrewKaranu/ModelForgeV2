"""Resolve evaluation submissions and score verified worker outputs in the controller."""

import io
from collections.abc import Iterable, Iterator, Mapping

from .artifact_store import ArtifactIntegrityError
from .chat_rendering import RecipeRefusedError, template_arguments
from .dataset_contracts import ArtifactRef, ConversationRow, DatasetManifest
from .dataset_store import DatasetStore
from .eval_scoring import case_from_row, count_overlap, score_case, supports_tool_calls, validate_report_suite
from .evaluation_contracts import (
    SCORER_VERSION,
    EvalAdapterModel,
    EvalBaseModel,
    EvalBaseTarget,
    EvalMetrics,
    EvalReport,
    EvalRequest,
    ResolvedEvalConfig,
)
from .job_ledger import JobError, JobLedger, TrainingAttempt
from .local_attempt_host import input_files
from .training_contracts import ArtifactFile, ConfigIssue, DatasetVersionRef, ModelArtifactManifest, ModelRecipe, SftConfigError
from .worker_protocol import EVAL_ADAPTER, EVAL_OUTPUT, EvalAttemptSpec, EvalRawCase


class EvalConfigError(SftConfigError):
    """An evaluation request with typed field issues."""


class _DatasetIdentityMismatch(ArtifactIntegrityError):
    """Verified manifest bytes belong to a different dataset version."""


def _refuse(field: tuple[str, ...], message: str) -> EvalConfigError:
    return EvalConfigError([ConfigIssue(code="invalid_value", message=message, field_path=field)])


def _manifest(ref: DatasetVersionRef, datasets: DatasetStore) -> tuple[bytes, DatasetManifest]:
    with datasets.artifacts.open(ref.manifest) as stream:
        raw = stream.read()
    manifest = DatasetManifest.model_validate_json(raw)
    if (manifest.dataset_id, manifest.version_id) != (ref.dataset_id, ref.version_id):
        raise _DatasetIdentityMismatch("The dataset manifest does not match its pinned identity.")
    return raw, manifest


def _rows(datasets: DatasetStore, manifest: DatasetManifest) -> Iterator[ConversationRow]:
    for shard in manifest.shards:
        with datasets.artifacts.open(shard.artifact) as stream:
            for line in stream:
                yield ConversationRow.model_validate_json(line)


def _training_rows(datasets: DatasetStore, refs: Iterable[DatasetVersionRef]) -> Iterator[ConversationRow]:
    for ref in refs:
        _, manifest = _manifest(ref, datasets)
        yield from _rows(datasets, manifest)


def _adapter(ledger: JobLedger, ref: ArtifactRef) -> tuple[EvalAdapterModel, ModelArtifactManifest]:
    with ledger.artifacts.open(ref) as stream:
        raw = stream.read()
    return EvalAdapterModel.from_manifest(raw), ModelArtifactManifest.model_validate_json(raw)


def _current_adapter_recipe(original: ModelRecipe, recipes: Mapping[str, ModelRecipe]) -> ModelRecipe:
    """Bind a new local evaluation to current trust, never rewrite the adapter's training recipe."""
    if not original.recipe_id.startswith("local-hf-"):
        return original
    field = ("target", "run_id")
    current = recipes.get(original.recipe_id)
    if current is None or current.status != "verified" or current.local_worker_sha256 is None:
        raise _refuse(field, "Run the adapter's local recipe smoke test on this worker before evaluating it.")
    # Only presentation and verification evidence may change. Exact model/tokenizer, template
    # arguments, quantization limits and all other serialized recipe behavior must be compatible.
    evidence = {"status", "local_worker_sha256", "runtime_id", "display_name"}
    if original.model_dump(exclude=evidence) != current.model_dump(exclude=evidence):
        raise _refuse(field, "The current recipe is not compatible with the adapter's saved training recipe.")
    return current


def resolve_eval(
    request: EvalRequest, recipes: Mapping[str, ModelRecipe], ledger: JobLedger, datasets: DatasetStore,
) -> ResolvedEvalConfig:
    """Resolve a new request to an immutable suite and exact model lineage."""
    target = request.target
    refs: tuple[DatasetVersionRef, ...] = ()
    if isinstance(target, EvalBaseTarget):
        recipe = recipes.get(target.recipe.recipe_id)
        if recipe is None or recipe.ref != target.recipe:
            raise _refuse(("target", "recipe"), "Choose a recipe and version installed on this controller.")
        if recipe.recipe_id.startswith("local-hf-") and recipe.status != "verified":
            raise _refuse(("target", "recipe"), "Run this local recipe’s smoke test before evaluating it.")
        quantization = target.quantization or recipe.defaults.quantization
        if quantization not in recipe.allowed_quantization:
            raise _refuse(("target", "quantization"), "This recipe does not support that quantization.")
        precision = None
        model = EvalBaseModel.from_recipe(recipe)
    else:
        try:
            run = ledger.get(target.run_id)
        except JobError as error:
            if error.code != "run_not_found":
                raise
            raise _refuse(("target", "run_id"), "Choose a succeeded training run with a saved adapter.") from None
        if run.kind != "sft" or run.state != "succeeded" or run.artifact is None:
            raise _refuse(("target", "run_id"), "Choose a succeeded training run with a saved adapter.")
        model, manifest = _adapter(ledger, run.artifact)
        if (manifest.run_id, manifest.attempt_id) != (run.run_id, run.attempt_id):
            raise _refuse(("target", "run_id"), "The saved adapter belongs to a different training run or attempt.")
        config = manifest.resolved_config
        recipe = _current_adapter_recipe(config.recipe, recipes)
        quantization, precision = model.quantization, model.precision
        refs = (config.train_dataset,)
        if config.validation_dataset is not None:
            refs += (config.validation_dataset,)
        if any((ref.dataset_id, ref.version_id) == (request.suite.dataset_id, request.suite.version_id) for ref in refs):
            raise _refuse(("suite",), "Choose a held-out suite different from the adapter's training and validation versions.")

    try:
        template_arguments(recipe)
    except RecipeRefusedError as error:
        raise _refuse(("target",), str(error)) from None
    if datasets.get_version_ref(request.suite.dataset_id, request.suite.version_id) != request.suite.manifest:
        raise _refuse(("suite",), "This suite version is not saved on this controller.")
    try:
        _, suite = _manifest(request.suite, datasets)
    except _DatasetIdentityMismatch:
        raise _refuse(("suite",), "The saved manifest belongs to a different dataset version.") from None
    cases = []
    for row in _rows(datasets, suite):
        try:
            case = case_from_row(row)
        except ValueError as error:
            raise _refuse(("suite",), str(error)) from None
        if case.kind == "tool_call" and not supports_tool_calls(recipe.chat_template_sha256, recipe.tool_format):
            raise _refuse(("suite",), "The recipe has no supported parser for the suite's tool calls.")
        cases.append(case)
    if len(cases) != suite.validation.accepted_rows or len({case.row_id for case in cases}) != len(cases):
        raise _refuse(("suite",), "The suite must contain the advertised number of uniquely identified rows.")
    try:
        overlap = count_overlap(cases, _training_rows(datasets, refs)) if isinstance(model, EvalAdapterModel) else None
    except _DatasetIdentityMismatch:
        raise _refuse(
            ("target", "run_id"), "The adapter's training or validation manifest belongs to a different dataset version.",
        ) from None
    return ResolvedEvalConfig(
        request=request, recipe=recipe, model=model, quantization=quantization,
        precision=precision, overlap=overlap, case_count=len(cases), scorer_version=SCORER_VERSION,
    )


def evaluation_spec(ledger: JobLedger, datasets: DatasetStore, attempt: TrainingAttempt) -> EvalAttemptSpec:
    config = ledger.evaluation_config(attempt)
    template_arguments(config.recipe)
    _, suite = _manifest(config.request.suite, datasets)
    adapter_files = ()
    if isinstance(config.model, EvalAdapterModel):
        model, manifest = _adapter(ledger, config.model.manifest)
        if model != config.model:
            raise ArtifactIntegrityError("The pinned adapter lineage does not match the submission.")
        adapter_files = tuple(
            ArtifactFile(path=f"{EVAL_ADAPTER}/{file.path}", artifact=file.artifact) for file in manifest.files
        )
    return EvalAttemptSpec(
        schema_version=1, run_id=attempt.run_id, attempt_id=attempt.attempt_id, fence=attempt.fence,
        config=config, suite=input_files("suite", (shard.artifact for shard in suite.shards)),
        adapter_files=adapter_files,
    )


def score_evaluation(
    ledger: JobLedger, datasets: DatasetStore, attempt: TrainingAttempt, output: ArtifactFile, raw: bytes,
) -> ArtifactRef:
    """Score raw outputs and verify the exact suite before staging the report for publication."""
    if output.path != EVAL_OUTPUT or ArtifactRef.from_bytes(raw) != output.artifact:
        raise ArtifactIntegrityError("The evaluation output does not match its journal reference.")
    config = ledger.evaluation_config(attempt)
    protocol, runtime = ledger.evaluation_values(attempt)
    manifest_bytes, suite = _manifest(config.request.suite, datasets)
    rows = tuple(_rows(datasets, suite))
    results = []
    for row, line in zip(rows, io.BytesIO(raw), strict=True):
        case = case_from_row(row)
        output_row = EvalRawCase.model_validate_json(line)
        if output_row.row_id != row.row_id:
            raise ValueError("Evaluation outputs must follow the pinned suite order")
        if (
            output_row.prompt_tokens + protocol.max_new_tokens > protocol.max_seq_length
            or output_row.output_tokens > protocol.max_new_tokens
            or (output_row.finish == "length" and output_row.output_tokens != protocol.max_new_tokens)
        ):
            raise ValueError("The worker's token counts do not match the pinned limits")
        results.append(score_case(
            case, chat_template_sha256=protocol.chat_template_sha256, scorer_version=protocol.scorer_version,
            tool_format=protocol.tool_format,
            **output_row.model_dump(exclude={"row_id"}),
        ))
    saved = tuple(results)
    report = EvalReport(
        schema_version=protocol.scorer_version, kind="eval_report", run_id=attempt.run_id,
        attempt_id=attempt.attempt_id, request=config.request,
        protocol=protocol, protocol_sha256=protocol.fingerprint(), model=config.model, runtime=runtime,
        results=saved, metrics=EvalMetrics.from_results(saved), overlap=config.overlap,
    )
    validate_report_suite(report, manifest_bytes, rows)
    return ledger.artifacts.put(io.BytesIO(report.model_dump_json().encode("utf-8")))
