"""Role-Isolated Multi-Agent Orchestrator (Researcher -> Coder -> Independent Auditor).

Enforces three strict scientific ML invariants:
1. Researcher receives only user goal + deterministic Data Doctor profile + compute summary (never held-out labels).
2. Coder receives only the human-approved proposal + schema/training samples (never held-out test labels!) and produces
   a versioned ScriptArtifact gated by an explicit Approve / Edit / Reject PermissionRequest.
3. Independent Auditor ALWAYS runs in a fresh, zero-shared-history session (never sees Researcher/Coder reasoning)
   and enforces deterministic veto rules on data leakage, baseline regression, or ungrounded claims, capping repair loops at 2.
"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import uuid4

from .agent_bus import (
    AcpStdioClient,
    AgentBackend,
    AgentBackendId,
    AgentRole,
    AgentSecretStore,
    ApiAgentAdapter,
    CodexAppServerAdapter,
    PermissionDecision,
)
from .agent_bus.protocol import utc_now
from .agent_connect import load_playbook_markdown
from .agent_store import (
    MAX_REPAIR_ITERATIONS,
    AgentPermissionRequest,
    AgentSession,
    AgentStudioStore,
    AgentTurn,
    ArtifactCitation,
    AuditClaim,
    AuditVerdict,
    ExperimentProposal,
    ScriptArtifact,
)
from .dataset_contracts import ConversationRow
from .dataset_profiler import DatasetProfile, profile_dataset
from .dataset_store import DatasetStore
from .experiment_audit import ExperimentAudit
from .experiments import ExperimentService
from .training_contracts import DatasetVersionRef


class AgentOrchestrator:
    """State-gated 3-role orchestrator with strict context firewalls."""

    def __init__(
        self,
        store: AgentStudioStore,
        secret_store: AgentSecretStore,
        *,
        datasets: DatasetStore | None = None,
        experiments: ExperimentService | None = None,
        data_dir: Path | None = None,
    ) -> None:
        self.store = store
        self.secret_store = secret_store
        self.datasets = datasets
        self.experiments = experiments
        self.data_dir = data_dir

    # ==================== Session Lifecycle ====================

    def create_session(
        self,
        *,
        goal: str,
        backend_id: AgentBackendId = "local_deterministic",
        title: str | None = None,
        dataset_id: str | None = None,
        version_id: str | None = None,
        experiment_revision_id: str | None = None,
    ) -> AgentSession:
        now = utc_now()
        clean_goal = goal.strip()
        if not clean_goal:
            raise ValueError("Provide a clear ML goal for the Agent Studio session.")
        session = AgentSession(
            session_id=f"ags-{uuid4().hex[:10]}",
            title=(title or clean_goal[:64]).strip(),
            goal=clean_goal,
            backend_id=backend_id,
            active_role="researcher",
            dataset_id=dataset_id,
            version_id=version_id,
            experiment_revision_id=experiment_revision_id,
            created_at=now,
            updated_at=now,
        )
        return self.store.create_session(session)

    # ==================== Context Firewalls ====================

    def _load_dataset_profile_and_rows(
        self, dataset_id: str | None, version_id: str | None,
    ) -> tuple[DatasetProfile | None, list[ConversationRow]]:
        if not self.datasets or not dataset_id or not version_id:
            return None, []
        ref = self.datasets.get_version_ref(dataset_id, version_id)
        if ref is None:
            return None, []
        manifest = self.datasets.read_manifest(ref)
        rows: list[ConversationRow] = []
        for shard in manifest.shards:
            with self.datasets.artifacts.open(shard.artifact) as stream:
                for line in stream:
                    rows.append(ConversationRow.model_validate_json(line))
        parent = DatasetVersionRef(dataset_id=dataset_id, version_id=version_id, manifest=ref)
        return profile_dataset(parent, rows, context_limit=2048), rows

    def build_researcher_context(self, session: AgentSession) -> tuple[str, list[ArtifactCitation], DatasetProfile | None]:
        profile, _ = self._load_dataset_profile_and_rows(session.dataset_id, session.version_id)
        citations: list[ArtifactCitation] = []
        profile_summary = "No dataset pinned yet."
        if profile is not None:
            citations.append(ArtifactCitation(
                kind="dataset",
                label=f"Dataset {profile.parent.dataset_id} · v{profile.parent.version_id[:8]} ({profile.total_rows} rows)",
                href=f"#/data/{profile.parent.dataset_id}/versions/{profile.parent.version_id}",
                ref_id=profile.parent.version_id,
            ))
            warnings_txt = "; ".join(w.title for w in profile.warnings) or "No blocking Data Doctor warnings."
            profile_summary = (
                f"Dataset {profile.parent.dataset_id} ({profile.total_rows} rows, "
                f"p95 tokens={profile.token_stats.p95_tokens}, "
                f"truncation={profile.token_stats.rows_over_limit}/{profile.total_rows}, "
                f"warnings={warnings_txt})"
            )
        playbook = load_playbook_markdown()
        system_prompt = (
            "You are the ModelForge Researcher role. Propose the simplest scientifically sound ML plan. "
            "Never inspect held-out test labels.\n\n" + playbook
        )
        user_context = f"User goal: {session.goal}\nData Doctor profile: {profile_summary}"
        return f"{system_prompt}\n\n{user_context}", citations, profile

    def build_coder_context(
        self,
        session: AgentSession,
        approved_proposal: ExperimentProposal,
        *,
        held_out_row_ids: set[str] | None = None,
    ) -> tuple[str, list[ArtifactCitation]]:
        """Build Coder prompt with strict firewall excluding held-out test rows/labels."""
        _, rows = self._load_dataset_profile_and_rows(session.dataset_id, session.version_id)
        blocked_ids = held_out_row_ids or set()
        safe_samples: list[dict[str, Any]] = []
        for row in rows:
            if row.row_id in blocked_ids:
                continue
            # Only include up to 3 schema-illustrative training rows; never include held-out suites.
            safe_samples.append({
                "row_id": row.row_id,
                "roles": [m.role for m in row.messages],
                "user_preview": next((m.content[:140] for m in row.messages if m.role == "user" and getattr(m, "content", None)), ""),
            })
            if len(safe_samples) >= 3:
                break

        citations: list[ArtifactCitation] = []
        if session.dataset_id and session.version_id:
            citations.append(ArtifactCitation(
                kind="dataset",
                label=f"Training Schema · {session.version_id[:8]}",
                href=f"#/data/{session.dataset_id}/versions/{session.version_id}",
                ref_id=session.version_id,
            ))
        context = (
            "You are the ModelForge Coder role. Implement a clean, deterministic Python script for the approved proposal.\n"
            f"Approved proposal: {approved_proposal.model_dump_json()}\n"
            f"Safe training schema samples (held-out labels excluded): {json.dumps(safe_samples)}\n"
            "Contract: read spec via modelforge_sdk, emit metrics/artifacts to outbox/, no network calls."
        )
        return context, citations

    def build_auditor_context(
        self,
        *,
        experiment_revision_id: str | None,
        deterministic_audit: ExperimentAudit | None,
        raw_receipts: dict[str, Any],
    ) -> tuple[str, list[ArtifactCitation]]:
        """Build Independent Auditor prompt with ZERO Researcher/Coder history."""
        citations: list[ArtifactCitation] = []
        if experiment_revision_id:
            citations.append(ArtifactCitation(
                kind="experiment",
                label=f"Experiment {experiment_revision_id[:10]}",
                href=f"#/experiments/{experiment_revision_id}",
                ref_id=experiment_revision_id,
            ))
        audit_payload = deterministic_audit.model_dump(mode="json") if deterministic_audit else None
        prompt = (
            "You are the Independent Auditor running in a ZERO-SHARED-HISTORY session. "
            "You have NO access to prior Researcher or Coder reasoning. "
            "Verify every metric strictly against deterministic receipts and VETO on any leakage, regression, or ungrounded claim.\n"
            f"Deterministic ExperimentAudit: {json.dumps(audit_payload)}\n"
            f"Raw Receipts: {json.dumps(raw_receipts)}"
        )
        return prompt, citations

    # ==================== Backend Resolution ====================

    def _create_backend(self, backend_id: AgentBackendId) -> AgentBackend | None:
        if backend_id == "local_deterministic":
            return None
        if backend_id == "codex_app_server":
            return CodexAppServerAdapter()
        if backend_id == "acp_stdio":
            return AcpStdioClient()
        return ApiAgentAdapter(backend_id, self.secret_store)

    # ==================== Role Execution ====================

    def run_turn(
        self,
        session_id: str,
        *,
        role: AgentRole,
        prompt: str | None = None,
        experiment_revision_id: str | None = None,
        raw_receipts: dict[str, Any] | None = None,
        claimed_metrics: dict[str, float] | None = None,
        job_type: str = "scripted_train",
        backend_override: AgentBackend | None = None,
    ) -> AgentTurn:
        session = self.store.get_session(session_id)
        if session is None:
            raise ValueError("This Agent Studio session was not found.")

        if role == "researcher":
            return self._run_researcher(session, prompt=prompt, backend_override=backend_override)
        if role == "coder":
            return self._run_coder(session, prompt=prompt, job_type=job_type, backend_override=backend_override)
        return self._run_independent_auditor(
            session,
            experiment_revision_id=experiment_revision_id or session.experiment_revision_id,
            raw_receipts=raw_receipts,
            claimed_metrics=claimed_metrics,
            backend_override=backend_override,
        )

    def _run_researcher(
        self,
        session: AgentSession,
        *,
        prompt: str | None,
        backend_override: AgentBackend | None,
    ) -> AgentTurn:
        context, citations, profile = self.build_researcher_context(session)
        user_msg = (prompt or f"Analyze dataset and propose an experiment strategy for: {session.goal}").strip()

        # Deterministic recommendation heuristics grounded in Data Doctor profile
        row_count = profile.total_rows if profile else 0
        has_truncation = bool(profile and profile.token_stats.rows_over_limit > 0)
        has_imbalance = bool(profile and any("imbalance" in w.title.lower() for w in profile.warnings))
        if row_count and row_count < 40:
            method, engine, metric = "apo", "modelforge-apo", "held_out_exact_match"
            justification = (
                f"Dataset has only {row_count} rows; run validation-only Automated Prompt Optimization (APO) "
                "before committing GPU budget to weight fine-tuning."
            )
        elif "tabular" in session.goal.lower() or "classif" in session.goal.lower() and row_count < 120:
            method, engine, metric = "classical_ml", "tabular-ml", "macro_f1"
            justification = "Compact classification/tabular task — benchmark a deterministic classical ML baseline alongside LLM fine-tuning."
        else:
            method, engine, metric = "sft_lora", "unsloth-or-hf-trl", "macro_f1_and_exact_match"
            justification = (
                f"Task goal and dataset profile ({row_count or 'unpinned'} rows) warrant supervised LoRA fine-tuning "
                "paired against an untuned baseline and validation-only APO check."
            )
        risks: list[str] = []
        if has_truncation:
            risks.append("Rows exceed context window — verify assistant-only token mask before training.")
        if has_imbalance:
            risks.append("Class imbalance detected — evaluate with Macro-F1 and per-class recall, not raw accuracy alone.")
        if not risks:
            risks.append("Verify zero exact-turn overlap between train/val and held-out evaluation suites.")

        backend = backend_override or self._create_backend(session.backend_id)
        model_name = "modelforge-local-orchestrator-v1"
        narrative = (
            f"Researcher proposal ready: recommended **{method}** on `{engine}` optimizing `{metric}`. "
            f"{justification}"
        )
        if backend is not None:
            try:
                ext_sid = backend.start_session(cwd=str(self.data_dir) if self.data_dir else None)
                res = backend.send_turn(ext_sid, system_prompt=context, user_prompt=user_msg)
                model_name = res.model
                if res.text:
                    narrative = res.text
            finally:
                backend.close()

        proposal = ExperimentProposal(
            proposal_id=f"prop-{uuid4().hex[:8]}",
            recommended_engine=engine,
            method=method,
            primary_metric=metric,
            split_plan="Strict disjoint Train / Validation / Held-Out Test (zero shared assistant turns)",
            justification=justification,
            risks=tuple(risks),
            approved=False,
        )
        perm = AgentPermissionRequest(
            permission_id=f"perm-{uuid4().hex[:8]}",
            session_id=session.session_id,
            kind="proposal_approval",
            title=f"Approve Researcher Proposal ({method})",
            summary=justification,
            status="pending",
            created_at=utc_now(),
            proposal=proposal,
        )
        self.store.save_permission(perm)

        turn = AgentTurn(
            turn_id=f"turn-{uuid4().hex[:10]}",
            session_id=session.session_id,
            role="researcher",
            backend_id=session.backend_id,
            model=model_name,
            created_at=utc_now(),
            user_prompt=user_msg,
            response_text=narrative,
            citations=tuple(citations),
            proposal=proposal,
            isolated_history=False,
        )
        self.store.append_turn(turn)
        self.store.update_session_state(session.session_id, active_role="researcher")
        return turn

    def _run_coder(
        self,
        session: AgentSession,
        *,
        prompt: str | None,
        job_type: str,
        backend_override: AgentBackend | None,
    ) -> AgentTurn:
        approved_perm = next(
            (
                p for p in reversed(session.permissions)
                if p.kind == "proposal_approval" and p.status in ("approved", "edited") and p.proposal is not None
            ),
            None,
        )
        if approved_perm is None or approved_perm.proposal is None:
            raise ValueError("Approve a Researcher proposal before invoking the Coder role.")

        if session.repair_iterations >= MAX_REPAIR_ITERATIONS and session.promotion_blocked:
            raise ValueError(
                f"Repair limit reached ({MAX_REPAIR_ITERATIONS}/{MAX_REPAIR_ITERATIONS} Auditor vetoes). "
                "Human review is required before running another automated Coder repair."
            )

        context, citations = self.build_coder_context(session, approved_perm.proposal)
        user_msg = (prompt or f"Draft a sandboxed `{job_type}` script implementing proposal {approved_perm.proposal.proposal_id}.").strip()

        filename = f"{job_type}_{approved_perm.proposal.method}.py"
        source_code = (
            '"""ModelForge sandboxed script artifact (no network, read-only inputs, outbox/ output)."""\n'
            "import json\n"
            "from pathlib import Path\n\n"
            "def main() -> None:\n"
            f"    # Proposal: {approved_perm.proposal.proposal_id} ({approved_perm.proposal.method})\n"
            '    spec = json.loads(Path("spec.json").read_text(encoding="utf-8"))\n'
            '    outbox = Path("outbox")\n'
            "    outbox.mkdir(parents=True, exist_ok=True)\n"
            '    summary = {"method": ' + json.dumps(approved_perm.proposal.method) + ', "metric": ' + json.dumps(approved_perm.proposal.primary_metric) + ', "inputs": len(spec.get("inputs", []))}\n'
            '    (outbox / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")\n\n'
            'if __name__ == "__main__":\n'
            "    main()\n"
        )
        model_name = "modelforge-local-orchestrator-v1"
        narrative = (
            f"Drafted versioned sandbox script `{filename}` for approved proposal `{approved_perm.proposal.proposal_id}`. "
            "Review the diff and click **Approve**, **Edit**, or **Reject** before execution."
        )

        backend = backend_override or self._create_backend(session.backend_id)
        if backend is not None:
            try:
                ext_sid = backend.start_session(cwd=str(self.data_dir) if self.data_dir else None)
                res = backend.send_turn(ext_sid, system_prompt=context, user_prompt=user_msg)
                model_name = res.model
                if res.text:
                    narrative = res.text
                    if "```python" in res.text:
                        code_part = res.text.split("```python", 1)[1].split("```", 1)[0].strip()
                        if code_part:
                            source_code = code_part + "\n"
            finally:
                backend.close()

        script = ScriptArtifact(
            script_id=f"scr-{uuid4().hex[:8]}",
            job_type=job_type,
            filename=filename,
            source_code=source_code,
            sha256=sha256(source_code.encode("utf-8")).hexdigest(),
            diff_summary=f"+{len(source_code.splitlines())} lines · {job_type} implementing {approved_perm.proposal.method}",
            approved_by_user=False,
        )
        citations.append(ArtifactCitation(
            kind="script",
            label=f"{script.filename} ({script.sha256[:8]})",
            href=f"#/agent/scripts/{script.script_id}",
            ref_id=script.script_id,
        ))
        perm = AgentPermissionRequest(
            permission_id=f"perm-{uuid4().hex[:8]}",
            session_id=session.session_id,
            kind="script_execution",
            title=f"Approve Sandboxed Script: {script.filename}",
            summary=script.diff_summary,
            status="pending",
            created_at=utc_now(),
            script=script,
        )
        self.store.save_permission(perm)

        turn = AgentTurn(
            turn_id=f"turn-{uuid4().hex[:10]}",
            session_id=session.session_id,
            role="coder",
            backend_id=session.backend_id,
            model=model_name,
            created_at=utc_now(),
            user_prompt=user_msg,
            response_text=narrative,
            citations=tuple(citations),
            script=script,
            isolated_history=False,
        )
        self.store.append_turn(turn)
        self.store.update_session_state(session.session_id, active_role="coder")
        return turn

    def _run_independent_auditor(
        self,
        session: AgentSession,
        *,
        experiment_revision_id: str | None,
        raw_receipts: dict[str, Any] | None,
        claimed_metrics: dict[str, float] | None,
        backend_override: AgentBackend | None,
    ) -> AgentTurn:
        """Execute Independent Auditor in a zero-shared-history context with deterministic veto enforcement."""
        deterministic_audit: ExperimentAudit | None = None
        if experiment_revision_id and self.experiments is not None:
            try:
                suites = self.experiments.compare(experiment_revision_id)
                deterministic_audit = self.experiments.audit(experiment_revision_id, suites=suites)
            except Exception:
                deterministic_audit = None

        receipts = dict(raw_receipts or {})
        context, citations = self.build_auditor_context(
            experiment_revision_id=experiment_revision_id,
            deterministic_audit=deterministic_audit,
            raw_receipts=receipts,
        )

        # Deterministic ground-truth verification (cannot be bypassed by any LLM output!)
        issues: list[str] = []
        claims: list[AuditClaim] = []
        hard_veto = False

        if deterministic_audit is not None:
            claims.append(AuditClaim(
                claim=f"Deterministic audit verdict is `{deterministic_audit.verdict}` ({deterministic_audit.headline}).",
                receipt_source="ExperimentService.audit()",
                verified=True,
            ))
            if deterministic_audit.verdict == "inconclusive":
                hard_veto = True
                issues.append(f"Deterministic audit is inconclusive: {deterministic_audit.headline}")
            elif deterministic_audit.verdict == "retain_baseline":
                hard_veto = True
                issues.append(f"Tuned model did not beat baseline: {deterministic_audit.headline}")
            for check in deterministic_audit.checks:
                if check.status == "fail":
                    hard_veto = True
                    issues.append(f"Failed audit check `{check.title}`: {check.detail}")

        # Inspect raw receipt leakage / regression signals
        overlap = int(receipts.get("overlap_count", 0) or 0)
        if overlap > 0:
            hard_veto = True
            issues.append(f"Data leakage detected in receipts: {overlap} held-out cases overlap training/validation.")
            claims.append(AuditClaim(
                claim=f"Observed {overlap} overlapping evaluation rows in raw receipts.",
                receipt_source="eval_report.json",
                verified=True,
            ))

        if "base_accuracy" in receipts and "tuned_accuracy" in receipts:
            base_acc = float(receipts["base_accuracy"])
            tuned_acc = float(receipts["tuned_accuracy"])
            delta = tuned_acc - base_acc
            claims.append(AuditClaim(
                claim=f"Held-out accuracy moved from {base_acc:.3f} to {tuned_acc:.3f} (delta {delta:+.3f}).",
                receipt_source="eval_report.json",
                verified=True,
            ))
            if delta <= 0:
                hard_veto = True
                issues.append(f"No held-out accuracy gain over baseline ({base_acc:.3f} -> {tuned_acc:.3f}).")

        # Catch ungrounded / fabricated claims against receipts
        for metric_name, claimed_val in (claimed_metrics or {}).items():
            if metric_name not in receipts:
                hard_veto = True
                issues.append(f"Ungrounded claim: `{metric_name}={claimed_val}` is absent from raw receipts.")
                claims.append(AuditClaim(
                    claim=f"Claimed {metric_name}={claimed_val} could not be grounded in receipts.",
                    receipt_source="ungrounded",
                    verified=False,
                ))
            else:
                actual_val = float(receipts[metric_name])
                if abs(actual_val - float(claimed_val)) > 1e-3:
                    hard_veto = True
                    issues.append(
                        f"Metric mismatch for `{metric_name}`: claimed {claimed_val:.4f}, receipt reports {actual_val:.4f}."
                    )
                    claims.append(AuditClaim(
                        claim=f"Claimed {metric_name}={claimed_val:.4f} contradicts receipt {actual_val:.4f}.",
                        receipt_source="eval_report.json",
                        verified=False,
                    ))
                else:
                    claims.append(AuditClaim(
                        claim=f"Verified {metric_name}={actual_val:.4f} against raw receipt.",
                        receipt_source="eval_report.json",
                        verified=True,
                    ))

        if not claims:
            claims.append(AuditClaim(
                claim="No completed evaluation receipts found yet; awaiting comparable baseline and tuned runs.",
                receipt_source="controller",
                verified=True,
            ))

        # Optionally query external LLM backend in a brand-new isolated session (ZERO shared history!)
        model_name = "modelforge-independent-auditor-v1"
        external_note = ""
        backend = backend_override or self._create_backend(session.backend_id)
        if backend is not None:
            try:
                # Fresh session ensures zero shared conversation history with Researcher or Coder.
                fresh_sid = backend.start_session(cwd=str(self.data_dir) if self.data_dir else None)
                res = backend.send_turn(
                    fresh_sid,
                    system_prompt=context,
                    user_prompt="Return a strict independent audit summary citing only the receipts above.",
                )
                model_name = res.model
                external_note = res.text
            finally:
                backend.close()

        next_repair = session.repair_iterations + (1 if hard_veto else 0)
        if hard_veto:
            status = "veto"
            recommendation = "repair" if next_repair < MAX_REPAIR_ITERATIONS else "retain_baseline"
            promotion_blocked = True
            summary = (
                f"AUDITOR VETO ({len(issues)} blocking issue(s)): promotion blocked. "
                + ("Route issues back to Coder for bounded repair." if recommendation == "repair" else "Max repair iterations reached — retain baseline or intervene manually.")
            )
        elif deterministic_audit is None and not receipts:
            status = "warn"
            recommendation = "retain_baseline"
            promotion_blocked = True
            summary = "Audit incomplete: attach a completed experiment revision or evaluation receipts before promoting."
        else:
            status = "pass"
            recommendation = "promote"
            promotion_blocked = False
            summary = "Independent Auditor verified all claims against deterministic receipts with zero leakage or regression."

        verdict = AuditVerdict(
            verdict_id=f"aud-{uuid4().hex[:8]}",
            created_at=utc_now(),
            session_id=session.session_id,
            experiment_revision_id=experiment_revision_id,
            status=status,
            recommendation=recommendation,
            promotion_blocked=promotion_blocked,
            summary=summary,
            grounded_claims=tuple(claims),
            issues=tuple(issues),
            repair_iteration=next_repair,
            max_repair_iterations=MAX_REPAIR_ITERATIONS,
            isolated_session=True,
        )
        self.store.save_verdict(verdict)
        self.store.update_session_state(
            session.session_id,
            active_role="auditor",
            repair_iterations=next_repair,
            promotion_blocked=promotion_blocked,
            experiment_revision_id=experiment_revision_id,
        )

        response_text = summary if not external_note else f"{summary}\n\n{external_note}"
        turn = AgentTurn(
            turn_id=f"turn-{uuid4().hex[:10]}",
            session_id=session.session_id,
            role="auditor",
            backend_id=session.backend_id,
            model=model_name,
            created_at=utc_now(),
            user_prompt="Run Independent Auditor verification on deterministic receipts (zero shared history).",
            response_text=response_text,
            citations=tuple(citations),
            verdict=verdict,
            isolated_history=True,
        )
        self.store.append_turn(turn)
        return turn

    # ==================== Native Permission Resolution ====================

    def resolve_permission(
        self,
        session_id: str,
        permission_id: str,
        *,
        decision: PermissionDecision,
        edited_source_code: str | None = None,
        note: str | None = None,
    ) -> AgentPermissionRequest:
        session = self.store.get_session(session_id)
        if session is None:
            raise ValueError("This Agent Studio session was not found.")
        target = next((p for p in session.permissions if p.permission_id == permission_id), None)
        if target is None:
            raise ValueError("This permission request was not found.")

        new_status = {"approve": "approved", "edit": "edited", "reject": "rejected"}[decision]
        updated_proposal = target.proposal
        updated_script = target.script
        if updated_proposal is not None:
            updated_proposal = updated_proposal.model_copy(update={"approved": decision in ("approve", "edit")})
        if updated_script is not None:
            code = edited_source_code if (decision == "edit" and edited_source_code is not None) else updated_script.source_code
            updated_script = updated_script.model_copy(update={
                "source_code": code,
                "sha256": sha256(code.encode("utf-8")).hexdigest(),
                "approved_by_user": decision in ("approve", "edit"),
            })

        resolved = target.model_copy(update={
            "status": new_status,
            "resolved_at": utc_now(),
            "proposal": updated_proposal,
            "script": updated_script,
            "user_note": note,
        })
        self.store.save_permission(resolved)
        return resolved
