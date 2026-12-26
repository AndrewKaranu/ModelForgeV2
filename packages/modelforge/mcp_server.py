"""Zero-dependency Model Context Protocol (MCP) server over stdio for ModelForge.

Exposes ModelForge's validated dataset profiling, evaluation diagnostics, APO comparison,
token-mask preview, and experiment audit layer to external subscription-backed coding agents
(Claude Code, Codex CLI, Gemini CLI, Cursor, Antigravity) with zero ToS violations.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from .agent_connect import load_playbook_markdown
from .apo_jobs import ApoRunRequest, run_apo_optimization
from .blind_review_store import EvalIntelligenceStore
from .compute_inventory import ComputeInventoryService
from .dataset_contracts import ConversationRow
from .dataset_profiler import profile_dataset
from .dataset_store import DatasetStore
from .eval_advanced_metrics import compare_advanced_metrics
from .eval_scoring import compare_reports
from .evaluation_contracts import EvalReport
from .experiments import ExperimentService
from .job_ledger import JobError, JobLedger
from .sft_jobs import SftCoordinator, load_training_setup
from .token_mask_preview import preview_token_masks
from .training_contracts import DatasetVersionRef

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "modelforge-mcp", "version": "0.1.0"}


@dataclass(frozen=True)
class McpToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]]


class ModelForgeMcpServer:
    """Standards-compliant MCP JSON-RPC 2.0 server backed by ModelForge services."""

    def __init__(
        self,
        data_dir: Path,
        *,
        runtime_dir: Path | None = None,
    ) -> None:
        self.data_dir = data_dir.expanduser().resolve()
        self.datasets = DatasetStore(self.data_dir)
        self.ledger = JobLedger(self.datasets.artifacts)
        self.ledger.migrate()
        setup = load_training_setup(runtime_dir, data_dir=self.data_dir) if runtime_dir is not None else None
        self.training = SftCoordinator(
            self.ledger,
            self.datasets,
            host=None,
            recipes=setup.recipes if setup is not None else None,
        )
        self.experiments = ExperimentService(self.ledger, self.datasets, self.training)
        self.eval_intel = EvalIntelligenceStore(self.data_dir)
        self.compute = ComputeInventoryService(self.data_dir, self.training)
        self._tools: dict[str, McpToolSpec] = {
            spec.name: spec for spec in self._register_tools()
        }

    # ==================== Helpers ====================

    def _resolve_version_ref(self, dataset_id: str, version_id: str) -> DatasetVersionRef:
        pinned = self.datasets.get_version_ref(dataset_id, version_id)
        if pinned is None:
            raise ValueError(f"Dataset version {dataset_id}/{version_id} was not found.")
        return DatasetVersionRef(dataset_id=dataset_id, version_id=version_id, manifest=pinned)

    def _read_rows(self, ref: DatasetVersionRef) -> list[ConversationRow]:
        manifest = self.datasets.read_manifest(ref.manifest)
        rows: list[ConversationRow] = []
        for shard in manifest.shards:
            with self.datasets.artifacts.open(shard.artifact) as stream:
                for line in stream:
                    rows.append(ConversationRow.model_validate_json(line))
        return rows

    def _load_eval_report(self, run_id: str) -> EvalReport:
        artifact = self.ledger.artifact(run_id)
        if not isinstance(artifact, EvalReport):
            raise ValueError(f"Run {run_id} does not have a published evaluation report.")
        return artifact

    # ==================== Tool Implementations ====================

    def _tool_list_datasets(self, args: dict[str, Any]) -> dict[str, Any]:
        limit = max(1, min(int(args.get("limit", 25)), 100))
        refs = self.datasets.list_latest_refs(offset=0, limit=limit)
        items = []
        for ref in refs:
            manifest = self.datasets.read_manifest(ref)
            items.append({
                "dataset_id": manifest.dataset_id,
                "version_id": manifest.version_id,
                "version_number": manifest.version_number,
                "name": manifest.name,
                "accepted_rows": manifest.validation.accepted_rows,
                "rejected_rows": manifest.validation.rejected_rows,
                "created_at": manifest.created_at.isoformat(),
            })
        return {"datasets": items, "total_returned": len(items)}

    def _tool_profile_dataset(self, args: dict[str, Any]) -> dict[str, Any]:
        dataset_id = str(args["dataset_id"])
        version_id = str(args["version_id"])
        max_seq_length = int(args.get("max_seq_length", 2048))
        ref = self._resolve_version_ref(dataset_id, version_id)
        rows = self._read_rows(ref)
        profile = profile_dataset(ref, rows, context_limit=max_seq_length)
        return profile.model_dump(mode="json")

    def _tool_sample_dataset_rows(self, args: dict[str, Any]) -> dict[str, Any]:
        dataset_id = str(args["dataset_id"])
        version_id = str(args["version_id"])
        limit = max(1, min(int(args.get("limit", 3)), 5))
        redact_assistant = bool(args.get("redact_assistant_labels", False))
        ref = self._resolve_version_ref(dataset_id, version_id)
        rows = self._read_rows(ref)[:limit]
        samples = []
        for row in rows:
            msgs = []
            for m in row.messages:
                if redact_assistant and m.role == "assistant":
                    msgs.append({"role": "assistant", "content": "[REDACTED_HELD_OUT_LABEL]"})
                else:
                    content = (getattr(m, "content", None) or "")[:400]
                    msgs.append({"role": m.role, "content": content})
            samples.append({"row_id": row.row_id, "messages": msgs})
        return {
            "dataset_id": dataset_id,
            "version_id": version_id,
            "samples": samples,
            "redacted_assistant_labels": redact_assistant,
        }

    def _tool_get_compute_inventory(self, _args: dict[str, Any]) -> dict[str, Any]:
        inventory = self.compute.read()
        return inventory.model_dump(mode="json")

    def _tool_list_engines_and_recipes(self, _args: dict[str, Any]) -> dict[str, Any]:
        options = self.training.options()
        return {
            "training_available": options.available,
            "recipes": [
                {
                    "recipe_id": r.recipe_id,
                    "recipe_version": r.recipe_version,
                    "display_name": r.display_name,
                    "status": r.status,
                    "runtime_id": r.runtime_id,
                    "max_seq_length_limit": r.max_seq_length_limit,
                    "allowed_quantization": list(r.allowed_quantization),
                }
                for r in options.recipes
            ],
            "workers": [w.worker_id for w in options.workers],
        }

    def _tool_list_experiments(self, args: dict[str, Any]) -> dict[str, Any]:
        limit = max(1, min(int(args.get("limit", 20)), 50))
        page = self.experiments.list(offset=0, limit=limit)
        return {
            "experiments": [
                {
                    "experiment_id": item.experiment_id,
                    "revision_id": item.revision_id,
                    "number": item.number,
                    "name": item.name,
                    "phase": item.phase,
                    "mode": item.mode,
                    "updated_at": item.updated_at.isoformat(),
                }
                for item in page.items
            ],
            "next_offset": page.next_offset,
        }

    def _tool_get_experiment_audit(self, args: dict[str, Any]) -> dict[str, Any]:
        revision_id = str(args["revision_id"])
        suites = self.experiments.compare(revision_id)
        audit = self.experiments.audit(revision_id, suites=suites)
        return {
            "revision_id": revision_id,
            "audit": audit.model_dump(mode="json"),
            "suites": [s.model_dump(mode="json") for s in suites],
        }

    def _tool_inspect_eval_failures(self, args: dict[str, Any]) -> dict[str, Any]:
        base_run_id = str(args["base_run_id"])
        tuned_run_id = str(args["tuned_run_id"])
        limit = max(1, min(int(args.get("limit", 10)), 25))
        base = self._load_eval_report(base_run_id)
        tuned = self._load_eval_report(tuned_run_id)
        comparison = compare_reports(base, tuned)
        rows = self._read_rows(base.protocol.suite)
        row_map = {r.row_id: r for r in rows}
        advanced = compare_advanced_metrics(base, tuned, row_map)
        base_map = {r.row_id: r for r in base.results}
        tuned_map = {r.row_id: r for r in tuned.results}
        failures = []
        if comparison.comparable:
            for change in comparison.rows:
                if change.change in ("regressed", "still_wrong"):
                    b_res = base_map.get(change.row_id)
                    t_res = tuned_map.get(change.row_id)
                    failures.append({
                        "row_id": change.row_id,
                        "kind": change.kind,
                        "change": change.change,
                        "base_output": (b_res.output or "")[:240] if b_res else "",
                        "tuned_output": (t_res.output or "")[:240] if t_res else "",
                    })
                    if len(failures) >= limit:
                        break
        return {
            "comparable": comparison.comparable,
            "comparison": comparison.model_dump(mode="json"),
            "advanced_metrics": advanced.model_dump(mode="json"),
            "failure_samples": failures,
        }

    def _tool_preview_token_mask(self, args: dict[str, Any]) -> dict[str, Any]:
        dataset_id = str(args["dataset_id"])
        version_id = str(args["version_id"])
        max_seq_length = int(args.get("max_seq_length", 1024))
        limit = max(1, min(int(args.get("limit", 3)), 5))
        ref = self._resolve_version_ref(dataset_id, version_id)
        rows = self._read_rows(ref)
        preview = preview_token_masks(rows, max_seq_length=max_seq_length, max_rows=limit)
        return preview.model_dump(mode="json")

    def _tool_compare_evaluations(self, args: dict[str, Any]) -> dict[str, Any]:
        base = self._load_eval_report(str(args["base_run_id"]))
        tuned = self._load_eval_report(str(args["tuned_run_id"]))
        comp = compare_reports(base, tuned)
        rows = self._read_rows(base.protocol.suite)
        adv = compare_advanced_metrics(base, tuned, {r.row_id: r for r in rows})
        return {
            "comparison": comp.model_dump(mode="json"),
            "advanced_metrics": adv.model_dump(mode="json"),
        }

    def _tool_run_apo_comparison(self, args: dict[str, Any]) -> dict[str, Any]:
        val_ref = self._resolve_version_ref(str(args["validation_dataset_id"]), str(args["validation_version_id"]))
        test_ref = self._resolve_version_ref(str(args["test_dataset_id"]), str(args["test_version_id"]))
        val_rows = self._read_rows(val_ref)
        test_rows = self._read_rows(test_ref)
        req = ApoRunRequest(
            validation_dataset=val_ref,
            test_suite=test_ref,
            backend=args.get("backend", "local_simulator"),
            max_rounds=int(args.get("max_rounds", 3)),
            confirm_external_send=bool(args.get("confirm_external_send", False)),
        )
        report = run_apo_optimization(req, val_rows, test_rows)
        self.eval_intel.save_apo_run(
            report.apo_id,
            report.experiment_revision_id,
            report.created_at.isoformat(),
            report.model_dump_json(),
        )
        return report.model_dump(mode="json")

    def _tool_approve_experiment_stage(self, args: dict[str, Any]) -> dict[str, Any]:
        revision_id = str(args["revision_id"])
        stage = str(args["stage"])
        confirm = bool(args.get("confirm", False))
        if not confirm:
            snapshot = self.experiments.snapshot(revision_id)
            return {
                "status": "confirmation_required",
                "revision_id": revision_id,
                "current_phase": snapshot.plan.phase,
                "requested_stage": stage,
                "message": "Re-invoke approve_experiment_stage with confirm=true after user approval.",
            }
        snapshot = self.experiments.approve(revision_id, stage)  # type: ignore[arg-type]
        return {
            "status": "approved",
            "revision_id": revision_id,
            "phase": snapshot.plan.phase,
        }

    def _register_tools(self) -> tuple[McpToolSpec, ...]:
        return (
            McpToolSpec(
                name="list_datasets",
                description="List published immutable datasets and their latest version IDs and row counts.",
                input_schema={"type": "object", "properties": {"limit": {"type": "integer", "default": 25}}},
                handler=self._tool_list_datasets,
            ),
            McpToolSpec(
                name="profile_dataset",
                description="Run deterministic Data Doctor diagnostics (token percentiles, truncation risk, class imbalance, duplicates).",
                input_schema={
                    "type": "object",
                    "required": ["dataset_id", "version_id"],
                    "properties": {
                        "dataset_id": {"type": "string"},
                        "version_id": {"type": "string"},
                        "max_seq_length": {"type": "integer", "default": 2048},
                    },
                },
                handler=self._tool_profile_dataset,
            ),
            McpToolSpec(
                name="sample_dataset_rows",
                description="Inspect up to 5 sample rows from a dataset version. Pass redact_assistant_labels=true for held-out suites.",
                input_schema={
                    "type": "object",
                    "required": ["dataset_id", "version_id"],
                    "properties": {
                        "dataset_id": {"type": "string"},
                        "version_id": {"type": "string"},
                        "limit": {"type": "integer", "default": 3},
                        "redact_assistant_labels": {"type": "boolean", "default": False},
                    },
                },
                handler=self._tool_sample_dataset_rows,
            ),
            McpToolSpec(
                name="get_compute_inventory",
                description="Read local host compute capabilities, GPU inventory, disk headroom, and runtime readiness.",
                input_schema={"type": "object", "properties": {}},
                handler=self._tool_get_compute_inventory,
            ),
            McpToolSpec(
                name="list_engines_and_recipes",
                description="List available training recipes, quantization options, sequence limits, and enrolled workers.",
                input_schema={"type": "object", "properties": {}},
                handler=self._tool_list_engines_and_recipes,
            ),
            McpToolSpec(
                name="list_experiments",
                description="List saved experiments and their latest revision phases.",
                input_schema={"type": "object", "properties": {"limit": {"type": "integer", "default": 20}}},
                handler=self._tool_list_experiments,
            ),
            McpToolSpec(
                name="get_experiment_audit",
                description="Compute the deterministic Experiment Audit Scorecard (promote_adapter / retain_baseline / inconclusive) and suite comparisons.",
                input_schema={
                    "type": "object",
                    "required": ["revision_id"],
                    "properties": {"revision_id": {"type": "string"}},
                },
                handler=self._tool_get_experiment_audit,
            ),
            McpToolSpec(
                name="inspect_eval_failures",
                description="Inspect regressed and still-wrong cases plus deterministic Macro-F1 and JSON field accuracy deltas between base and tuned runs.",
                input_schema={
                    "type": "object",
                    "required": ["base_run_id", "tuned_run_id"],
                    "properties": {
                        "base_run_id": {"type": "string"},
                        "tuned_run_id": {"type": "string"},
                        "limit": {"type": "integer", "default": 10},
                    },
                },
                handler=self._tool_inspect_eval_failures,
            ),
            McpToolSpec(
                name="preview_token_mask",
                description="Preview assistant-only loss token masking and context truncation on a dataset version.",
                input_schema={
                    "type": "object",
                    "required": ["dataset_id", "version_id"],
                    "properties": {
                        "dataset_id": {"type": "string"},
                        "version_id": {"type": "string"},
                        "max_seq_length": {"type": "integer", "default": 1024},
                        "limit": {"type": "integer", "default": 3},
                    },
                },
                handler=self._tool_preview_token_mask,
            ),
            McpToolSpec(
                name="compare_evaluations",
                description="Compare two completed evaluation runs with paired deltas and expanded classification/JSON metrics.",
                input_schema={
                    "type": "object",
                    "required": ["base_run_id", "tuned_run_id"],
                    "properties": {
                        "base_run_id": {"type": "string"},
                        "tuned_run_id": {"type": "string"},
                    },
                },
                handler=self._tool_compare_evaluations,
            ),
            McpToolSpec(
                name="run_apo_comparison",
                description="Run validation-only Automated Prompt Optimization (APO) with strict split isolation and compare on the held-out suite.",
                input_schema={
                    "type": "object",
                    "required": ["validation_dataset_id", "validation_version_id", "test_dataset_id", "test_version_id"],
                    "properties": {
                        "validation_dataset_id": {"type": "string"},
                        "validation_version_id": {"type": "string"},
                        "test_dataset_id": {"type": "string"},
                        "test_version_id": {"type": "string"},
                        "backend": {"type": "string", "default": "local_simulator"},
                        "max_rounds": {"type": "integer", "default": 3},
                        "confirm_external_send": {"type": "boolean", "default": False},
                    },
                },
                handler=self._tool_run_apo_comparison,
            ),
            McpToolSpec(
                name="approve_experiment_stage",
                description="Preview or approve a pending experiment stage (baseline or training). Requires confirm=true to mutate.",
                input_schema={
                    "type": "object",
                    "required": ["revision_id", "stage"],
                    "properties": {
                        "revision_id": {"type": "string"},
                        "stage": {"type": "string", "enum": ["baseline", "training"]},
                        "confirm": {"type": "boolean", "default": False},
                    },
                },
                handler=self._tool_approve_experiment_stage,
            ),
        )

    # ==================== JSON-RPC 2.0 Dispatcher ====================

    def handle_message(self, message: Mapping[str, Any]) -> dict[str, Any] | None:
        method = message.get("method")
        msg_id = message.get("id")
        params = message.get("params") or {}

        # Notifications have no id and expect no reply.
        if msg_id is None:
            return None

        try:
            if method == "initialize":
                return self._ok(msg_id, {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                        "prompts": {"listChanged": False},
                    },
                    "serverInfo": SERVER_INFO,
                })

            if method == "ping":
                return self._ok(msg_id, {})

            if method == "tools/list":
                return self._ok(msg_id, {
                    "tools": [
                        {
                            "name": spec.name,
                            "description": spec.description,
                            "inputSchema": spec.input_schema,
                        }
                        for spec in self._tools.values()
                    ],
                })

            if method == "tools/call":
                name = str(params.get("name") or "")
                arguments = params.get("arguments") or {}
                spec = self._tools.get(name)
                if spec is None:
                    return self._err(msg_id, -32602, f"Unknown tool: {name}")
                try:
                    result = spec.handler(dict(arguments))
                    return self._ok(msg_id, {
                        "content": [{"type": "text", "text": json.dumps(result, indent=2)}],
                        "structuredContent": result,
                        "isError": False,
                    })
                except (ValueError, KeyError, JobError) as exc:
                    return self._ok(msg_id, {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                        "isError": True,
                    })

            if method == "resources/list":
                return self._ok(msg_id, {
                    "resources": [
                        {
                            "uri": "modelforge://playbook/researcher-coder-auditor",
                            "name": "ModelForge Researcher-Coder-Auditor Playbook",
                            "mimeType": "text/markdown",
                            "description": "Strict ML discipline for inspecting datasets, isolating splits, and verifying experiment audits.",
                        },
                    ],
                })

            if method == "resources/read":
                uri = str(params.get("uri") or "")
                if uri == "modelforge://playbook/researcher-coder-auditor":
                    return self._ok(msg_id, {
                        "contents": [{
                            "uri": uri,
                            "mimeType": "text/markdown",
                            "text": load_playbook_markdown(),
                        }],
                    })
                return self._err(msg_id, -32602, f"Unknown resource URI: {uri}")

            if method == "prompts/list":
                return self._ok(msg_id, {
                    "prompts": [
                        {"name": "modelforge-researcher", "description": "Analyze a dataset profile and propose the simplest sound ML experiment."},
                        {"name": "modelforge-auditor", "description": "Audit an experiment revision strictly from deterministic receipts and flag leakage or regressions."},
                    ],
                })

            if method == "prompts/get":
                pname = str(params.get("name") or "")
                playbook = load_playbook_markdown()
                if pname == "modelforge-researcher":
                    return self._ok(msg_id, {
                        "description": "Researcher role prompt",
                        "messages": [{"role": "user", "content": {"type": "text", "text": f"Act as ModelForge Researcher.\n\n{playbook}"}}],
                    })
                if pname == "modelforge-auditor":
                    return self._ok(msg_id, {
                        "description": "Independent Auditor role prompt",
                        "messages": [{"role": "user", "content": {"type": "text", "text": f"Act as ModelForge Independent Auditor with zero trust in prior reasoning.\n\n{playbook}"}}],
                    })
                return self._err(msg_id, -32602, f"Unknown prompt: {pname}")

            return self._err(msg_id, -32601, f"Method not found: {method}")
        except Exception as exc:  # pragma: no cover - defensive boundary
            return self._err(msg_id, -32603, f"Internal error ({type(exc).__name__})")

    @staticmethod
    def _ok(msg_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    @staticmethod
    def _err(msg_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}

    def serve_stdio(self, inp: TextIO = sys.stdin, out: TextIO = sys.stdout) -> int:
        """Serve newline-delimited JSON-RPC 2.0 requests on stdin/stdout."""
        for raw_line in inp:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                reply = self._err(None, -32700, "Parse error")
                out.write(json.dumps(reply) + "\n")
                out.flush()
                continue
            if not isinstance(msg, dict):
                continue
            reply = self.handle_message(msg)
            if reply is not None:
                out.write(json.dumps(reply) + "\n")
                out.flush()
        return 0
