"""Immutable diagnostic protocol for two pinned public benchmarks, separate from domain evals."""

import argparse
import json
import os
import re
import sys
from collections.abc import Callable, Sequence
from contextlib import redirect_stdout
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat

from .benchmark_canary_errors import CanaryOutputError, CanaryRefused
from .benchmark_canary_ids import FROZEN_CASES
from .dataset_contracts import Sha256Digest, _Contract

HARNESS_VERSION = "0.4.13"
HARNESS_COMMIT = "ddd67220430a2470529f25fd5c05a576ca1057a0"
HARNESS_REPO = "https://github.com/EleutherAI/lm-evaluation-harness"
PROTOCOL = "modelforge-public-diagnostic-v1"
SAMPLE_SIZE = 32
MAX_NEW_TOKENS = 1280
TASKS = ("arc_challenge", "ifeval")
IFEVAL_METRICS = ("prompt_level_strict_acc", "inst_level_strict_acc", "prompt_level_loose_acc", "inst_level_loose_acc")


@dataclass(frozen=True)
class Pin:
    source: str
    revision: str
    path: str
    config: str | None
    split: str
    sha256: str
    rows: int


ARC = Pin("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453",
          "ARC-Challenge/test-00000-of-00001.parquet", "ARC-Challenge", "test",
          "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9", 1172)
IFEVAL = Pin("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84",
             "ifeval_input_data.jsonl", None, "train",
             "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2", 541)


def digest(value) -> str:
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return sha256(data.encode("utf-8")).hexdigest()


def pinned_bytes(path: Path, pin: Pin) -> bytes:
    with path.open("rb") as stream:
        raw = stream.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024 or sha256(raw).hexdigest() != pin.sha256:
        raise CanaryRefused(f"The {pin.source} input does not match the pinned {pin.split} file checksum.")
    return raw


def _arc_rows(raw: bytes) -> list[dict]:
    try:
        from pyarrow import BufferReader
        from pyarrow.parquet import ParquetFile
    except ImportError:
        raise CanaryRefused("The optional canary environment needs pyarrow to read the pinned ARC Parquet.") from None
    # The file is already in memory and small. Synchronous reads also avoid
    # leaving dataset scanner threads to be torn down during interpreter exit.
    parquet = ParquetFile(BufferReader(raw))
    return parquet.read(columns=["id", "question", "choices", "answerKey"], use_threads=False).to_pylist()


def _rank(task: str, key: str) -> bytes:
    return sha256(f"modelforge-diagnostic-v1:{task}:{key}".encode()).digest()


def _source_id(task: str, row: dict) -> str:
    if task == "arc_challenge":
        value = row.get("id")
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_&+-]{1,96}", value):
            raise CanaryRefused("A pinned ARC row has no supported source ID.")
        return value
    value = row.get("key")
    if type(value) is not int or value < 0:
        raise CanaryRefused("A pinned IFEval row has no supported source key.")
    return str(value)


@dataclass(frozen=True)
class Case:
    task: Literal["arc_challenge", "ifeval"]
    position: int
    id: str
    doc: dict

    @property
    def key(self) -> str:
        return f"{self.task}:{self.id}"

    @property
    def input_sha256(self) -> str:
        return digest(self.doc)


def _freeze(task: Literal["arc_challenge", "ifeval"], rows: Sequence[dict], count: int,
            expected: Sequence[tuple[int, str]], *, full: bool = False) -> tuple[Case, ...]:
    if len(rows) != count:
        raise CanaryRefused("The pinned benchmark row count changed.")
    keys = [_source_id(task, row) for row in rows]
    if len(set(keys)) != len(keys):
        raise CanaryRefused("The pinned benchmark has duplicate source IDs.")
    indices = sorted(sorted(range(count), key=lambda i: _rank(task, keys[i]))[:SAMPLE_SIZE])
    if [(i, keys[i]) for i in indices] != list(expected):
        raise CanaryRefused("The benchmark source IDs or frozen order do not match the diagnostic protocol.")
    return tuple(Case(task, i, keys[i], rows[i]) for i in (range(count) if full else indices))


def load_cases(arc_path: Path, ifeval_path: Path, *,
               arc_reader: Callable[[bytes], list[dict]] = _arc_rows, tasks=TASKS, full=False) -> tuple[Case, ...]:
    arc_raw, ifeval_raw = pinned_bytes(arc_path, ARC), pinned_bytes(ifeval_path, IFEVAL)
    arc = _freeze("arc_challenge", arc_reader(arc_raw), ARC.rows, FROZEN_CASES["arc_challenge"], full=full)
    ifeval = _freeze("ifeval", [json.loads(line) for line in ifeval_raw.splitlines()], IFEVAL.rows, FROZEN_CASES["ifeval"], full=full)
    for case in arc:
        arc_request(case)
    for case in ifeval:
        ifeval_request(case)
    return tuple(c for c in arc + ifeval if c.task in tasks)


def arc_request(case: Case) -> tuple[str, tuple[str, ...], int]:
    row = case.doc
    question = row.get("question")
    choice = row.get("choices")
    if not isinstance(question, str) or not question.strip() or not isinstance(choice, dict):
        raise CanaryRefused("The pinned ARC row has an invalid question or choices.")
    texts, labels = choice.get("text"), choice.get("label")
    if (not isinstance(texts, list) or not isinstance(labels, list) or not 2 <= len(texts) == len(labels) <= 8
            or any(not isinstance(x, str) or not x.strip() for x in (*texts, *labels))
            or len(set(labels)) != len(labels) or row.get("answerKey") not in labels):
        raise CanaryRefused("The pinned ARC choice labels or answer are invalid.")
    # Mirrors v0.4.13 arc_challenge + arc_easy, zero-shot, no chat template, target_delimiter = one space.
    return f"Question: {question}\nAnswer:", tuple(texts), labels.index(row["answerKey"])


def ifeval_request(case: Case) -> tuple[str, int]:
    row = case.doc
    prompt, instructions, kwargs = row.get("prompt"), row.get("instruction_id_list"), row.get("kwargs")
    if (not isinstance(prompt, str) or not prompt.strip() or not isinstance(instructions, list) or not instructions
            or not isinstance(kwargs, list) or len(instructions) != len(kwargs)
            or any(not isinstance(name, str) or not name for name in instructions)
            or any(not isinstance(args, dict) for args in kwargs)):
        raise CanaryRefused("A pinned IFEval record has invalid prompt or instruction metadata.")
    return prompt, len(instructions)


class CaseEvidence(_Contract):
    key: str
    input_sha256: Sha256Digest
    state: Literal["scored", "failed", "not_attempted"]
    likelihoods: tuple[FiniteFloat, ...] | None = None
    strict: tuple[bool, ...] | None = None
    loose: tuple[bool, ...] | None = None
    reason: Literal["backend_failure", "previous_case_failed"] | None = None


class Leg(_Contract):
    target: Literal["base", "adapter"]
    protocol_sha256: Sha256Digest
    execution_sha256: Sha256Digest
    cases: tuple[CaseEvidence, ...]
    elapsed_seconds: Annotated[FiniteFloat, Field(ge=0)] | None = None
    peak_vram_mib: Annotated[FiniteFloat, Field(ge=0)] | None = None


def protocol_facts(cases: Sequence[Case]) -> dict:
    from dataclasses import asdict

    selected = tuple(task for task in TASKS if any(c.task == task for c in cases))
    expected = [(t, i, k) for t in selected for i, k in FROZEN_CASES[t]]
    actual = [(c.task, c.position, c.id) for c in cases]
    full = actual != expected
    if not selected or (full and [(c.task, c.position) for c in cases] != [
        (t, i) for t in selected for i in range((ARC if t == "arc_challenge" else IFEVAL).rows)
    ]):
        raise CanaryRefused("The report does not cover the pinned benchmark rows in source order.")
    if full:
        for t in selected:
            rows = [c for c in cases if c.task == t]
            if any(rows[i].id != k for i, k in FROZEN_CASES[t]):
                raise CanaryRefused("Full split does not contain the expected diagnostic IDs.")
    return {
        "protocol": (PROTOCOL if not full and selected == TASKS else
                     f"modelforge-public-{'full' if full else 'diagnostic'}-v2:{','.join(selected)}"),
        "label": "Full pinned split" if full else "Diagnostic subset",
        "harness": {"version": HARNESS_VERSION, "revision": HARNESS_COMMIT},
        "tracking": "public_canary_only",
        "fewshot": 0, "chat_template": False, "batch_size": 1, "seed": 0,
        "arc_challenge": {**asdict(ARC), "method": "conditional_loglikelihood", "metrics": ["acc", "acc_norm"]},
        "ifeval": {**asdict(IFEVAL), "method": "generate_until", "greedy": True, "max_new_tokens": MAX_NEW_TOKENS,
                   "metrics": list(IFEVAL_METRICS)},
        "cases": [{"key": case.key, "position": case.position, "input_sha256": case.input_sha256} for case in cases],
    }


def _verify_leg(leg: Leg, cases: Sequence[Case]) -> None:
    if [(x.key, x.input_sha256) for x in leg.cases] != [(case.key, case.input_sha256) for case in cases]:
        raise CanaryRefused("A benchmark leg is missing, has reordered, or has substituted cases.")
    stopped = False
    for case, output in zip(cases, leg.cases, strict=True):
        has_metrics = any(x is not None for x in (output.likelihoods, output.strict, output.loose))
        if output.state == "failed":
            if has_metrics or output.reason != "backend_failure" or stopped:
                raise CanaryRefused("A failed case is not valid benchmark evidence.")
            stopped = True
        elif output.state == "not_attempted":
            if has_metrics or not stopped or output.reason != "previous_case_failed":
                raise CanaryRefused("An unattempted case is not valid benchmark evidence.")
        elif stopped or output.reason is not None:
            raise CanaryRefused("A benchmark leg resumed without matching its immutable execution.")
        elif case.task == "arc_challenge":
            _, choices, _ = arc_request(case)
            if (output.likelihoods is None or len(output.likelihoods) != len(choices)
                    or any(x > 0 for x in output.likelihoods) or output.strict is not None or output.loose is not None):
                raise CanaryRefused("ARC requires one finite loglikelihood per choice, not a generated letter.")
        else:
            _, count = ifeval_request(case)
            if output.likelihoods is not None or len(output.strict or ()) != count or len(output.loose or ()) != count:
                raise CanaryRefused("IFEval instruction-level scores do not match the pinned instructions.")
            if any(s and not l for s, l in zip(output.strict or (), output.loose or (), strict=True)):
                raise CanaryRefused("IFEval strict success cannot become loose failure.")


def _summary(leg: Leg, cases: Sequence[Case]) -> dict:
    answer = {}
    for task in TASKS:
        rows = [(case, output) for case, output in zip(cases, leg.cases, strict=True) if case.task == task]
        if not rows:
            continue
        counts = {state: sum(x.state == state for _, x in rows) for state in ("scored", "failed", "not_attempted")}
        complete = bool(rows) and counts["scored"] == len(rows)
        scores = None
        if complete and task == "arc_challenge":
            arc_acc, arc_norm = [], []
            for case, out in rows:
                _, choices, gold = arc_request(case)
                ll = out.likelihoods or ()
                indices = range(len(choices))
                arc_acc.append(max(indices, key=lambda i: ll[i]) == gold)
                arc_norm.append(max(indices, key=lambda i: ll[i] / len(choices[i])) == gold)
            scores = {"acc": fmean(arc_acc), "acc_norm": fmean(arc_norm)}
        elif complete:
            strict = [out.strict or () for _, out in rows]
            loose = [out.loose or () for _, out in rows]
            scores = {
                "prompt_level_strict_acc": fmean(map(all, strict)), "inst_level_strict_acc": fmean(x for row in strict for x in row),
                "prompt_level_loose_acc": fmean(map(all, loose)), "inst_level_loose_acc": fmean(x for row in loose for x in row),
            }
        denominators = {"prompts": len(rows)}
        if task == "ifeval":
            denominators["instructions"] = sum(ifeval_request(case)[1] for case, _ in rows)
        answer[task] = {**counts, "planned": denominators, "scores": scores}
    return answer


def paired_report(protocol: dict, cases: Sequence[Case], base: Leg, adapter: Leg) -> dict:
    if protocol.get("benchmark") != protocol_facts(cases):
        raise CanaryRefused("Report protocol does not match the frozen benchmark facts.")
    expected = digest(protocol)
    if ((base.target, adapter.target) != ("base", "adapter") or
            base.protocol_sha256 != expected or adapter.protocol_sha256 != expected or
            "worker" not in protocol or base.execution_sha256 != digest(protocol["worker"]) or
            base.execution_sha256 != adapter.execution_sha256):
        raise CanaryRefused("Baseline and adapter must share the same frozen protocol and execution environment.")
    _verify_leg(base, cases)
    _verify_leg(adapter, cases)
    summaries = {"base": _summary(base, cases), "adapter": _summary(adapter, cases)}
    deltas = {}
    for task in summaries["base"]:
        a, b = (summaries[key][task]["scores"] for key in ("base", "adapter"))
        deltas[task] = None if a is None or b is None else {metric: b[metric] - score for metric, score in a.items()}
    changes = []
    for case, first, second in zip(cases, base.cases, adapter.cases, strict=True):
        if first.state != "scored" or second.state != "scored":
            continue
        if case.task == "arc_challenge":
            _, choices, gold = arc_request(case)
            def outcomes(e):
                values = e.likelihoods
                return {"acc": max(range(len(choices)), key=lambda i: values[i]) == gold,
                        "acc_norm": max(range(len(choices)), key=lambda i: values[i]/len(choices[i])) == gold}
        else:
            def outcomes(e):
                return {"prompt_strict":all(e.strict),"prompt_loose":all(e.loose),
                        "instructions_strict":list(e.strict),"instructions_loose":list(e.loose)}
        before, after = outcomes(first), outcomes(second)
        if before != after:
            changes.append({"id":case.key, "position":case.position,"base":before,"adapter":after})
    return {
        "changed_cases":changes,
        "schema_version": 1, "label": protocol["benchmark"]["label"], "protocol": protocol, "protocol_sha256": expected,
        "leaderboard_score": False, "summaries": summaries, "adapter_minus_base": deltas,
        "legs": [base.model_dump(mode="json"), adapter.model_dump(mode="json")],
    }


def _sync_output_directory(folder: Path) -> None:
    fd = os.open(folder, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _preflight_output(output: Path) -> None:
    if os.path.lexists(output):
        raise CanaryOutputError("The output path already exists. Choose a new file; reports are never replaced.")
    try:
        with TemporaryDirectory(prefix=".benchmark-output-probe-", dir=output.parent) as folder:
            probe = Path(folder) / "report"
            with os.fdopen(os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
                stream.write(b"probe")
                stream.flush()
                os.fsync(stream.fileno())
            os.link(probe, Path(folder) / "published")
            _sync_output_directory(output.parent)
    except OSError:
        raise CanaryOutputError(
            "The output directory must support writing and durable hard-link publication. Choose another directory."
        ) from None


def _publish(output: Path, report: dict) -> None:
    data = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    with TemporaryDirectory(prefix=".benchmark-canary-", dir=output.parent) as folder:
        staged = Path(folder) / "report"
        with os.fdopen(os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(staged, output)  # Atomic publication without replacing a previous report.
        try:
            _sync_output_directory(output.parent)
        except OSError:
            raise CanaryOutputError(
                "The report was linked, but its directory could not be synced. Inspect the output before retrying."
            ) from None


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check-inputs", "check-worker", "run"))
    parser.add_argument("--arc", type=Path, required=True)
    parser.add_argument("--ifeval", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, help="ModelForge download from a successful training run.")
    parser.add_argument("--runtime-lock", type=Path, help="Path to the original pinned Unsloth uv.lock.")
    parser.add_argument("--output", type=Path, help="New local JSON report path, required for run.")
    options = parser.parse_args(arguments)
    try:
        if options.action != "check-inputs" and (not options.adapter or not options.runtime_lock):
            parser.error("check-worker/run require --adapter and --runtime-lock")
        if options.action == "run":
            if not options.output:
                parser.error("run needs a new --output file; it never overwrites a report")
            _preflight_output(options.output)
        with redirect_stdout(sys.stderr):
            cases = load_cases(options.arc, options.ifeval)
        if options.action == "check-inputs":
            print(json.dumps(protocol_facts(cases), indent=2))
            return 0
        # Optional dependencies can announce themselves. Reserve stdout for the CLI response.
        with redirect_stdout(sys.stderr):
            from .benchmark_canary_worker import worker

            result = worker(cases, options.adapter, options.runtime_lock, run=options.action == "run")
        if options.action == "run":
            try:
                _publish(options.output, result)
            except FileExistsError:
                raise CanaryOutputError("The output path appeared during the run. The existing file was not replaced.") from None
            except OSError:
                raise CanaryOutputError("Could not publish the report at the output path. Check storage and permissions.") from None
            complete = all(x["state"] == "scored" for leg in result["legs"] for x in leg["cases"])
            print("Wrote diagnostic subset report." if complete else "Wrote an incomplete diagnostic report. Inspect the failures; no incomplete task delta is valid.")
            return 0 if complete else 1
        print(json.dumps(result, indent=2))
        return 0
    except CanaryRefused as error:
        print(f"Canary refused: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Canary interrupted; no partial report was published.", file=sys.stderr)
        return 130
    except (OSError, ValueError, ImportError):
        print("Canary refused: could not read the pinned inputs, worker environment or verified adapter.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
