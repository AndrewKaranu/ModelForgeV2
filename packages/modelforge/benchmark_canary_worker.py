"""Optional local-only worker. No task YAML, remote model code, or installation."""

import gc
import importlib.metadata as metadata
import importlib.util
import json
import os
import random
import re
import socket
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Literal
from unittest.mock import patch

from .adapter_export import unpack_export
from .base_snapshot import BaseModelUnavailableError, find_base_snapshot
from .benchmark_canary import (
    HARNESS_COMMIT, HARNESS_REPO, HARNESS_VERSION, MAX_NEW_TOKENS,
    Case, CaseEvidence, Leg, arc_request, digest, ifeval_request, paired_report, protocol_facts,
)
from .benchmark_canary_errors import CanaryRefused
from .process_lock import gpu_lock_path, try_lock
from .training_contracts import ModelArtifactManifest
from .unsloth_loading import load_adapter, load_base, load_tokenizer
from .worker_preflight import _runtime_id, check_host, check_runtime

_RECIPE = ("llama-3.2-1b-instruct-qlora", 2)
_BASE = ("unsloth/Llama-3.2-1B-Instruct-bnb-4bit", "fcecd050a91025151bbf518e41a5577c356efdce")
_LOCK_SHA256 = "c09710a61d0d8519be35b36363c9fefd499fce67e928b232ed0305d99bb4e16e"

_CACHES = {
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
    "UNSLOTH_DISABLE_STATISTICS": "1", "DO_NOT_TRACK": "1",
}


def _no_network(*args, **kwargs):
    raise CanaryRefused("The local canary does not access the network or download dependencies.")


@contextmanager
def _offline():
    # Don't inherit provider tokens. In-process socket protection is a second line of defense, not an OS sandbox.
    clean = {key: value for key, value in os.environ.items()
             if key in {"PATH", "HOME", "LANG", "LC_ALL", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "TMPDIR", "CC",
                        "HF_HOME", "HF_HUB_CACHE", "XDG_STATE_HOME", "XDG_CACHE_HOME", "NLTK_DATA"}}
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, {**clean, **_CACHES}, clear=True))
        stack.enter_context(patch.object(socket.socket, "connect", _no_network))
        stack.enter_context(patch.object(socket.socket, "connect_ex", _no_network))
        stack.enter_context(patch.object(socket, "create_connection", _no_network))
        stack.enter_context(patch.object(socket, "getaddrinfo", _no_network))
        yield


def check_harness() -> None:
    try:
        dist = metadata.distribution("lm_eval")
        installed = json.loads(dist.read_text("direct_url.json") or "{}")
        expected_file = Path(dist.locate_file("lm_eval/__init__.py")).resolve()
        spec = importlib.util.find_spec("lm_eval")
        recorded = installed.get("vcs_info", {})
        url = installed.get("url", "")
        if (dist.version != HARNESS_VERSION or not isinstance(url, str) or url.rstrip("/").removesuffix(".git") != HARNESS_REPO
                or recorded.get("vcs") != "git" or recorded.get("commit_id") != HARNESS_COMMIT
                or installed.get("dir_info") or not spec or not spec.origin or not expected_file.is_file()
                or Path(spec.origin).resolve() != expected_file):
            raise ValueError
    except (ValueError, TypeError, AttributeError, metadata.PackageNotFoundError, ImportError):
        raise CanaryRefused("Install the pinned EleutherAI harness commit in a separate local canary environment.") from None


def _check_recipe(manifest: ModelArtifactManifest) -> None:
    config = manifest.resolved_config
    recipe = config.recipe
    if ((recipe.recipe_id, recipe.recipe_version) != _RECIPE
            or (recipe.base_model.repo_id, recipe.base_model.revision) != _BASE
            or recipe.tokenizer_revision != _BASE[1] or config.settings.quantization != "4bit"
            or recipe.max_seq_length_limit != 2048):
        raise CanaryRefused("This canary only supports the pinned Llama 3.2 1B 4-bit training recipe (version 2).")


def _check_lock(lock: Path, manifest: ModelArtifactManifest) -> tuple[str, dict[str, str]]:
    import tomllib

    if lock.name != "uv.lock" or not lock.is_file():
        raise CanaryRefused("Use the pinned training runtime's uv.lock.")
    with lock.open("rb") as source:
        data = source.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024 or sha256(data).hexdigest() != _LOCK_SHA256:
        raise CanaryRefused("The file does not match the canary's pinned Llama training lock.")
    locked = tomllib.loads(data.decode())["package"]
    package = next((p for p in locked if p["name"] == "unsloth"), None)
    if not package or _runtime_id(data, package.get("version")) != manifest.resolved_config.recipe.runtime_id:
        raise CanaryRefused("The runtime lock does not match the one recorded on the published adapter.")
    production = {row["name"]: row["version"] for row in locked if row.get("source") != {"virtual": "."}}
    return sha256(data).hexdigest(), production


def _verify_overlay(locked: dict[str, str], installed: dict[str, str]) -> None:
    if any(installed.get(name) != version for name, version in locked.items()):
        raise CanaryRefused("The canary dependency overlay changed the locked training packages; resolve it without changing them.")


def _packages() -> dict[str, str]:
    # Record the actual dependency overlay as well as the original training lock; do not call it a resolved lock.
    versions = {}
    for dist in metadata.distributions():
        name = dist.metadata.get("Name", "")
        if name:
            key = re.sub(r"[-_.]+", "-", name).lower()
            if key in versions and versions[key] != dist.version:
                raise CanaryRefused("The canary environment contains conflicting installed versions.")
            versions[key] = dist.version
    return versions


def _load_harness():
    check_harness()
    try:
        # Unsloth must perform its patches before any transformers/PEFT import.
        from unsloth import FastLanguageModel
        import langdetect
        import nltk
        import numpy
        import torch

        # Pinned IFEval imports a helper that auto-downloads if punkt_tab is absent. Refuse before importing it.
        try:
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            raise CanaryRefused("Pre-stage the trusted NLTK punkt_tab data in this canary environment.") from None
        with patch.object(nltk, "download", _no_network):
            from lm_eval.api.instance import Instance
            from lm_eval.models.huggingface import HFLM
            from lm_eval.tasks.ifeval.utils import process_results
    except ImportError:
        raise CanaryRefused("Optional harness, Hugging Face or IFEval dependencies are missing; check the separate local environment.") from None
    return FastLanguageModel, torch, numpy, langdetect, Instance, HFLM, process_results


def _prefit(cases: Sequence[Case], tokenizer, context: int) -> None:
    for case in cases:
        if case.task == "arc_challenge":
            prompt, choices, _ = arc_request(case)
            if any(len(tokenizer.encode(f"{prompt} {choice}", add_special_tokens=True)) > context for choice in choices):
                raise CanaryRefused("An ARC prompt/choice would overflow the saved recipe's context limit.")
        else:
            prompt, _ = ifeval_request(case)
            if getattr(tokenizer, "truncation_side", None) not in {"left", "right"}:
                raise CanaryRefused("The pinned tokenizer has an unsupported truncation policy.")
            if len(tokenizer.encode(prompt, add_special_tokens=True)) + MAX_NEW_TOKENS > context:
                raise CanaryRefused("IFEval does not fit the recipe context at 1,280 new tokens; no truncation or lower cap was used.")


def _instances(backend, cases: Sequence[Case], instance):
    made = []
    for case in cases:
        if case.task == "arc_challenge":
            context, choices, _ = arc_request(case)
            args = [(context, f" {choice}") for choice in choices]
            # Exact pinned backend tokenization, including joining context and continuation at the boundary.
            if any(not continuation or len(prefix) + len(continuation) > backend.max_length
                   for prefix, continuation in (backend._encode_pair(*arg) for arg in args)):
                raise CanaryRefused("An ARC likelihood request does not fit the loaded model without truncation.")
            kind = "loglikelihood"
        else:
            prompt, _ = ifeval_request(case)
            if len(backend.tok_encode(prompt)) + MAX_NEW_TOKENS > backend.max_length:
                raise CanaryRefused("A pinned IFEval request would truncate context in the loaded model.")
            args, kind = [(prompt, {"until": [], "do_sample": False, "temperature": 0.0, "max_gen_toks": MAX_NEW_TOKENS})], "generate_until"
        made.append(tuple(instance(kind, case.doc, arguments, i, (case.task, case.position, 1)) for i, arguments in enumerate(args)))
    return tuple(made)


def score_cases(cases: Sequence[Case], backend, instance, ifeval_scorer, *, checkpoint=None) -> tuple[CaseEvidence, ...]:
    # Confirm the exact backend's fit and request construction for all cases before attempting inference.
    requests = _instances(backend, cases, instance)
    result: list[CaseEvidence] = []
    failed = False
    for case, query in zip(cases, requests, strict=True):
        facts = {"key": case.key, "input_sha256": case.input_sha256}
        if checkpoint is not None:
            restored = checkpoint(case, None)
            if restored is not None:
                result.append(restored)
                continue
        if failed:
            result.append(CaseEvidence(**facts, state="not_attempted", reason="previous_case_failed"))
            continue
        try:
            if case.task == "arc_challenge":
                outputs = backend.loglikelihood(list(query), disable_tqdm=True)
                if len(outputs) != len(query) or any(type(score) not in {float, int} or score > 0
                                                    or type(greedy) is not bool for score, greedy in outputs):
                    raise ValueError
                result.append(CaseEvidence(**facts, state="scored", likelihoods=tuple(x[0] for x in outputs)))
            else:
                outputs = backend.generate_until(list(query), disable_tqdm=True)
                if len(outputs) != 1 or not isinstance(outputs[0], str):
                    raise ValueError
                scored = ifeval_scorer(case.doc, outputs)
                strict, loose = scored["inst_level_strict_acc"], scored["inst_level_loose_acc"]
                _, expected = ifeval_request(case)
                if (len(strict) != expected or len(loose) != expected or any(type(x) is not bool for x in (*strict, *loose))
                        or scored["prompt_level_strict_acc"] is not all(strict) or scored["prompt_level_loose_acc"] is not all(loose)
                        or any(s and not l for s, l in zip(strict, loose, strict=True))):
                    raise ValueError
                result.append(CaseEvidence(**facts, state="scored", strict=tuple(strict), loose=tuple(loose)))
        except Exception:
            # Preserve coverage, then stop the leg. An OOM/invalid response is not a wrong answer.
            failed = True
            result.append(CaseEvidence(**facts, state="failed", reason="backend_failure"))
        if checkpoint is not None and result[-1].state == "scored":
            checkpoint(case, result[-1])
    return tuple(result)


def _implementation_hashes() -> dict[str, str]:
    names = (
        "benchmark_canary.py", "benchmark_canary_errors.py", "benchmark_canary_ids.py", "benchmark_canary_worker.py",
        "adapter_export.py", "base_snapshot.py", "unsloth_loading.py", "chat_rendering.py", "worker_preflight.py",
    )
    return {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in names}


def worker(cases: Sequence[Case], adapter_zip: Path, runtime_lock: Path, *, run: bool, journal=None) -> dict:
    with _offline(), TemporaryDirectory(prefix="modelforge-public-canary-") as directory:
        adapter = Path(directory) / "adapter"
        # Check and unpack the same archive descriptor; don't verify one path and open another.
        with adapter_zip.open("rb") as stream:
            adapter_sha = file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            manifest = unpack_export(stream, adapter)
        _check_recipe(manifest)
        lock_sha, production = _check_lock(runtime_lock, manifest)
        installed = _packages()
        _verify_overlay(production, installed)
        config, recipe = manifest.resolved_config, manifest.resolved_config.recipe
        if config.precision is None:
            raise CanaryRefused("The adapter does not record a resolved training precision.")
        if check_host():
            raise CanaryRefused("The canary worker needs the project's supported Linux NVIDIA GPU environment.")
        lock = try_lock(gpu_lock_path())
        if lock is None:
            raise CanaryRefused("The GPU is busy. Let training or evaluation finish before running the canary.")
        try:
            FastLanguageModel, torch, numpy, langdetect, Instance, HFLM, score = _load_harness()
            measured = check_runtime(torch, recipe, runtime_lock.parent)
            if (measured.issues or measured.runtime is None or measured.runtime.packages != manifest.runtime.packages
                    or (config.precision == "bf16" and measured.precision != "bf16")):
                raise CanaryRefused("The worker does not match the adapter's pinned runtime or training precision.")
            snapshot = find_base_snapshot(recipe)
            _prefit(cases, load_tokenizer(snapshot, recipe), recipe.max_seq_length_limit)
            protocol = {
                "benchmark": protocol_facts(cases),
                "model": {
                    "base": recipe.base_model.model_dump(mode="json"), "tokenizer_revision": recipe.tokenizer_revision,
                    "recipe_id": recipe.recipe_id, "recipe_version": recipe.recipe_version,
                    "config_sha256": config.config_sha256, "base_quantization": config.settings.quantization,
                    "precision": config.precision, "context": recipe.max_seq_length_limit,
                    "adapter_zip_sha256": adapter_sha, "adapter_artifact_id": manifest.artifact_id,
                },
                "worker": {"original_runtime_lock_sha256": lock_sha, "runtime": measured.runtime.model_dump(mode="json"),
                           "installed_versions": installed,
                           "implementation_sha256": _implementation_hashes()},
            }
            if not run:
                return {"ready_for_attempt": True, "model_inference_verified": False, "protocol": protocol,
                        "protocol_sha256": digest(protocol)}
            execution = digest(protocol["worker"])
            protocol_sha = digest(protocol)
            legs = []
            for target in ("base", "adapter"):
                started = monotonic()
                random.seed(0)
                numpy.random.seed(0)
                torch.manual_seed(0)
                langdetect.DetectorFactory.seed = 0
                torch.cuda.reset_peak_memory_stats()
                leg: Literal["base", "adapter"] = target
                model = load_base(recipe, snapshot, quantization=config.settings.quantization, precision=config.precision,
                                  max_seq_length=recipe.max_seq_length_limit)
                if target == "adapter":
                    model = load_adapter(model, adapter)
                FastLanguageModel.for_inference(model)
                if getattr(model, "max_seq_length", 0) < recipe.max_seq_length_limit:
                    raise CanaryRefused("The loaded model did not apply the pinned context length.")
                # Use the same cached, recipe-checked tokenizer and same initialized local backend for each leg.
                backend = HFLM(pretrained=model, tokenizer=load_tokenizer(snapshot, recipe), backend="causal", batch_size=1,
                               max_length=recipe.max_seq_length_limit, trust_remote_code=False, truncation=False,
                               logits_cache=False, parallelize=False)
                checkpoint = None if journal is None else journal.bind(protocol_sha, leg)
                evidence = score_cases(cases, backend, Instance, score, checkpoint=checkpoint)
                torch.cuda.synchronize()
                legs.append(Leg(target=leg, protocol_sha256=protocol_sha, execution_sha256=execution, cases=evidence,
                                elapsed_seconds=monotonic() - started,
                                peak_vram_mib=torch.cuda.max_memory_allocated() / 1024 ** 2))
                del backend, model
                gc.collect()
                torch.cuda.empty_cache()
            after = check_runtime(torch, recipe, runtime_lock.parent)
            if (
                after.issues or after.runtime != measured.runtime or _packages() != protocol["worker"]["installed_versions"]
                or _implementation_hashes() != protocol["worker"]["implementation_sha256"]
            ):
                raise CanaryRefused("The execution environment changed during the paired run.")
            return paired_report(protocol, cases, legs[0], legs[1])
        except BaseModelUnavailableError:
            raise CanaryRefused("Cache the exact pinned base revision locally before trying the canary.") from None
        finally:
            os.close(lock)
