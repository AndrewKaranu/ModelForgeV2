import json
import unittest
from dataclasses import replace

from modelforge.dataset_contracts import ArtifactRef
from modelforge.experiment_planner import (
    ApproveStage,
    ExperimentDefinition,
    ExperimentPlan,
    RetryRun,
    RunOutcome,
    StepIdentity,
    SubmitRun,
    plan_experiment,
)
from modelforge.training_contracts import DatasetVersionRef


def dataset(dataset_id, version_id="v1"):
    return DatasetVersionRef(
        dataset_id=dataset_id,
        version_id=version_id,
        manifest=ArtifactRef.from_bytes(f"{dataset_id}/{version_id}".encode()),
    )


def replace_manifest(ref):
    return ref.model_copy(update={"manifest": ArtifactRef.from_bytes(b"other manifest")})


class ExperimentPlannerTests(unittest.TestCase):
    def setUp(self):
        self.definition = ExperimentDefinition("revision-1", "automatic", dataset("train"), (dataset("held-out"),))
        self.baseline, = self.definition.steps_for("baseline")
        self.training, = self.definition.steps_for("training")
        self.tuned, = self.definition.steps_for("tuned")
        self.baseline_done = {self.baseline: RunOutcome("base-run", "succeeded")}
        self.training_done = {**self.baseline_done, self.training: RunOutcome("train-run", "succeeded")}
        self.tuned_done = {**self.training_done, self.tuned: RunOutcome("tuned-run", "succeeded")}

    def test_automatic_progression_through_verified_export(self):
        self.assertEqual(plan_experiment(self.definition, {}), ExperimentPlan("baseline", (SubmitRun(self.baseline),)))
        self.assertEqual(plan_experiment(self.definition, self.baseline_done),
                         ExperimentPlan("training", (SubmitRun(self.training),)))
        self.assertEqual(plan_experiment(self.definition, self.training_done),
                         ExperimentPlan("tuned", (SubmitRun(self.tuned),)))
        self.assertEqual(plan_experiment(self.definition, self.tuned_done), ExperimentPlan("compare", ("compare",)))
        self.assertEqual(plan_experiment(self.definition, self.tuned_done, comparison="compatible"),
                         ExperimentPlan("export", ("compare", "export")))
        self.assertEqual(plan_experiment(self.definition, self.tuned_done, comparison="compatible", export_verified=True),
                         ExperimentPlan("complete", ("compare",)))

    def test_pause_after_baseline_requires_only_training_approval(self):
        definition = replace(self.definition, mode="pause_after_baseline")
        self.assertEqual(plan_experiment(definition, {}), ExperimentPlan("baseline", (SubmitRun(self.baseline),)))
        self.assertEqual(plan_experiment(definition, self.baseline_done),
                         ExperimentPlan("awaiting_approval", (ApproveStage("training"),)))
        approvals = frozenset({"training"})
        self.assertEqual(plan_experiment(definition, self.baseline_done, approvals=approvals),
                         ExperimentPlan("training", (SubmitRun(self.training),)))
        self.assertEqual(plan_experiment(definition, self.training_done, approvals=approvals),
                         ExperimentPlan("tuned", (SubmitRun(self.tuned),)))

    def test_manual_needs_explicit_approval_for_each_run_stage(self):
        definition = replace(self.definition, mode="manual")
        for stage, step, outcomes, earlier in (
            ("baseline", self.baseline, {}, frozenset()),
            ("training", self.training, self.baseline_done, frozenset({"baseline"})),
            ("tuned", self.tuned, self.training_done, frozenset({"baseline", "training"})),
        ):
            with self.subTest(stage=stage):
                self.assertEqual(plan_experiment(definition, outcomes, approvals=earlier),
                                 ExperimentPlan("awaiting_approval", (ApproveStage(stage),)))
                self.assertEqual(plan_experiment(definition, outcomes, approvals=earlier | {stage}),
                                 ExperimentPlan(stage, (SubmitRun(step),)))
        self.assertEqual(plan_experiment(definition, {}, approvals=frozenset({"training", "tuned"})),
                         ExperimentPlan("awaiting_approval", (ApproveStage("baseline"),)))

    def test_all_four_baselines_and_tuned_suites_gate_progression(self):
        definition = replace(self.definition, suites=tuple(dataset(f"suite-{i}") for i in range(4)))
        baselines = definition.steps_for("baseline")
        tuned = definition.steps_for("tuned")
        self.assertEqual(plan_experiment(definition, {}).actions, tuple(SubmitRun(step) for step in baselines))
        outcomes = {step: RunOutcome(f"base-{i}", "succeeded") for i, step in enumerate(baselines[:3])}
        self.assertEqual(plan_experiment(definition, outcomes), ExperimentPlan("baseline", (SubmitRun(baselines[3]),)))
        for state in ("queued", "validating", "running", "finalizing"):
            with self.subTest(state=state):
                outcomes[baselines[3]] = RunOutcome("base-3", state)
                self.assertEqual(plan_experiment(definition, outcomes), ExperimentPlan("baseline"))
        outcomes[baselines[3]] = RunOutcome("base-3", "succeeded")
        self.assertEqual(plan_experiment(definition, outcomes), ExperimentPlan("training", (SubmitRun(self.training),)))
        outcomes[self.training] = RunOutcome("train-run", "finalizing")
        self.assertEqual(plan_experiment(definition, outcomes), ExperimentPlan("training"))
        outcomes[self.training] = RunOutcome("train-run", "succeeded")
        self.assertEqual(plan_experiment(definition, outcomes).actions, tuple(SubmitRun(step) for step in tuned))
        outcomes.update({step: RunOutcome(f"tuned-{i}", "succeeded") for i, step in enumerate(tuned[:3])})
        self.assertEqual(plan_experiment(definition, outcomes, comparison="compatible", export_verified=True),
                         ExperimentPlan("tuned", (SubmitRun(tuned[3]),)))
        outcomes[tuned[3]] = RunOutcome("tuned-3", "succeeded")
        self.assertEqual(plan_experiment(definition, outcomes), ExperimentPlan("compare", ("compare",)))

    def test_terminal_step_failure_or_cancellation_requires_a_new_revision(self):
        for step, earlier in ((self.baseline, {}), (self.training, self.baseline_done), (self.tuned, self.training_done)):
            for state in ("failed", "cancelled"):
                with self.subTest(step=step.stage, state=state):
                    outcomes = {**earlier, step: RunOutcome("problem-run", state)}
                    self.assertEqual(plan_experiment(self.definition, outcomes),
                                     ExperimentPlan("needs_attention", ("revise",), (step,)))

    def test_terminal_sibling_blocks_interrupted_retry_and_missing_submissions(self):
        definition = replace(self.definition, suites=(*self.definition.suites, dataset("second"), dataset("third")))
        training_done = {
            step: RunOutcome(f"base-{i}", "succeeded")
            for i, step in enumerate(definition.steps_for("baseline"))
        }
        training_done[self.training] = RunOutcome("train-run", "succeeded")
        for stage, earlier in (("baseline", {}), ("tuned", training_done)):
            first, second, _ = definition.steps_for(stage)
            for terminal in ("failed", "cancelled"):
                for states in ((terminal, "interrupted"), ("interrupted", terminal)):
                    with self.subTest(stage=stage, states=states):
                        outcomes = {**earlier, first: RunOutcome("first-run", states[0]),
                                    second: RunOutcome("second-run", states[1])}
                        self.assertEqual(plan_experiment(definition, outcomes),
                                         ExperimentPlan("needs_attention", ("revise",), (first, second)))

    def test_interrupted_baseline_retries_same_run_and_keeps_approval(self):
        definition = replace(self.definition, mode="manual", suites=(*self.definition.suites, dataset("second")))
        first, second = definition.steps_for("baseline")
        approvals = frozenset({"baseline"})
        outcomes = {first: RunOutcome("original-run", "interrupted")}
        self.assertEqual(plan_experiment(definition, outcomes, approvals=approvals),
                         ExperimentPlan("needs_attention", (RetryRun(first, "original-run"),), (first,)))
        outcomes[first] = RunOutcome("original-run", "queued")
        self.assertEqual(plan_experiment(definition, outcomes, approvals=approvals),
                         ExperimentPlan("baseline", (SubmitRun(second),)))
        outcomes[first] = RunOutcome("original-run", "succeeded")
        outcomes[second] = RunOutcome("second-run", "succeeded")
        self.assertEqual(plan_experiment(definition, outcomes, approvals=approvals),
                         ExperimentPlan("awaiting_approval", (ApproveStage("training"),)))

    def test_interrupted_training_advances_only_after_same_run_succeeds(self):
        outcomes = {**self.baseline_done, self.training: RunOutcome("train-run", "interrupted")}
        self.assertEqual(plan_experiment(self.definition, outcomes),
                         ExperimentPlan("needs_attention", (RetryRun(self.training, "train-run"),), (self.training,)))
        outcomes[self.training] = RunOutcome("train-run", "running")
        self.assertEqual(plan_experiment(self.definition, outcomes), ExperimentPlan("training"))
        outcomes[self.training] = RunOutcome("train-run", "succeeded")
        self.assertEqual(plan_experiment(self.definition, outcomes), ExperimentPlan("tuned", (SubmitRun(self.tuned),)))

    def test_experiment_cancellation_suppresses_every_action(self):
        for outcomes in ({}, self.baseline_done, self.training_done, self.tuned_done,
                         {self.baseline: RunOutcome("base-run", "interrupted")},
                         {self.baseline: RunOutcome("base-run", "failed")},
                         {self.baseline: RunOutcome("base-run", "cancelled")}):
            with self.subTest(outcomes=outcomes):
                self.assertEqual(plan_experiment(self.definition, outcomes, cancelled=True), ExperimentPlan("cancelled"))
        self.assertEqual(plan_experiment(self.definition, self.tuned_done, cancelled=True, comparison="incompatible"),
                         ExperimentPlan("cancelled"))

    def test_cancellation_intent_waits_for_bound_work_without_actions(self):
        definition = replace(self.definition, suites=(*self.definition.suites, dataset("second"), dataset("third")))
        first, second, _ = definition.steps_for("baseline")
        outcomes = {second: RunOutcome("second-run", "interrupted")}
        for state in ("queued", "validating", "running", "finalizing"):
            with self.subTest(state=state):
                outcomes[first] = RunOutcome("first-run", state)
                self.assertEqual(plan_experiment(definition, outcomes, cancelled=True), ExperimentPlan("cancelling"))
        outcomes[first] = RunOutcome("first-run", "succeeded")
        self.assertEqual(plan_experiment(definition, outcomes, cancelled=True), ExperimentPlan("cancelled"))

    def test_cancellation_waits_for_worker_exit_even_after_run_has_stopped(self):
        for state in ("succeeded", "failed", "cancelled", "interrupted"):
            with self.subTest(state=state):
                outcome = RunOutcome("base-run", state, worker_active=True)
                self.assertEqual(plan_experiment(self.definition, {self.baseline: outcome}, cancelled=True),
                                 ExperimentPlan("cancelling"))
                self.assertEqual(plan_experiment(self.definition, {self.baseline: replace(outcome, worker_active=False)},
                                                 cancelled=True), ExperimentPlan("cancelled"))

    def test_cancellation_still_validates_run_bindings(self):
        for step in (replace(self.baseline, revision_id="another-revision"),
                     replace(self.baseline, dataset=dataset("held-out", "v2")),
                     replace(self.baseline, dataset=replace_manifest(self.baseline.dataset))):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, "declared experiment steps"):
                plan_experiment(self.definition, {step: RunOutcome("base-run", "running")}, cancelled=True)
        with self.assertRaisesRegex(ValueError, "only one step"):
            plan_experiment(self.definition, {**self.baseline_done, self.training: RunOutcome("base-run", "running")},
                            cancelled=True)

    def test_incompatible_comparison_blocks_export(self):
        self.assertEqual(plan_experiment(self.definition, self.tuned_done, comparison="incompatible", export_verified=True),
                         ExperimentPlan("needs_attention", ("revise",)))
        self.assertEqual(plan_experiment(self.definition, self.tuned_done, export_verified=True),
                         ExperimentPlan("compare", ("compare",)))

    def test_lost_reply_and_fresh_snapshot_reconstruct_the_same_submissions(self):
        definition = replace(self.definition, mode="pause_after_baseline",
                             suites=(*self.definition.suites, dataset("held-out", "v2")))
        first_base, second_base = definition.steps_for("baseline")
        first_tuned, second_tuned = definition.steps_for("tuned")
        original = plan_experiment(definition, {})
        # Rebuild from scalar values and committed dataset refs, without reusing any planner objects.
        record = json.loads(json.dumps({
            "revision_id": definition.revision_id,
            "mode": definition.mode,
            "training_dataset": definition.training_dataset.model_dump(mode="json"),
            "suites": [suite.model_dump(mode="json") for suite in definition.suites],
            "runs": [
                {"stage": step.stage, "dataset": step.dataset.model_dump(mode="json"),
                 "run_id": run_id, "state": "succeeded"}
                for step, run_id in ((second_tuned, "tuned-v2"), (first_base, "base-v1"),
                                     (first_tuned, "tuned-v1"), (self.training, "train-run"),
                                     (second_base, "base-v2"))
            ],
            "approvals": ["training"],
            "comparison": "compatible",
            "export_verified": True,
        }))
        reloaded = ExperimentDefinition(
            record["revision_id"], record["mode"], DatasetVersionRef.model_validate(record["training_dataset"]),
            tuple(DatasetVersionRef.model_validate(suite) for suite in record["suites"]),
        )
        replayed = plan_experiment(reloaded, {})
        self.assertEqual(replayed, original)
        self.assertEqual(tuple(action.idempotency_key for action in replayed.actions),
                         tuple(action.idempotency_key for action in original.actions))
        self.assertEqual(replayed.actions[0].idempotency_key,
                         "experiment-v1-42f8d81b85c7d90ce92143585217d334a33736d571eeae00a97c1563fbb8b9e7")
        for action in replayed.actions:
            self.assertRegex(action.idempotency_key, r"^[!-~]{1,128}$")
        approvals = frozenset(record["approvals"])
        outcomes = {
            StepIdentity(reloaded.revision_id, item["stage"], DatasetVersionRef.model_validate(item["dataset"])):
                RunOutcome(item["run_id"], item["state"])
            for item in record["runs"]
        }
        self.assertEqual(plan_experiment(reloaded, {second_base: outcomes[second_base]}, approvals=approvals),
                         ExperimentPlan("baseline", (SubmitRun(first_base),)))
        baseline_outcomes = {step: outcome for step, outcome in outcomes.items() if step.stage == "baseline"}
        self.assertEqual(plan_experiment(reloaded, baseline_outcomes, approvals=approvals),
                         ExperimentPlan("training", (SubmitRun(self.training),)))
        partial_tuned = {step: outcome for step, outcome in outcomes.items() if step != first_tuned}
        self.assertEqual(plan_experiment(reloaded, partial_tuned, approvals=approvals),
                         ExperimentPlan("tuned", (SubmitRun(first_tuned),)))
        partial_tuned[second_tuned] = replace(outcomes[second_tuned], state="interrupted")
        self.assertEqual(plan_experiment(reloaded, partial_tuned, approvals=approvals),
                         ExperimentPlan("needs_attention", (RetryRun(second_tuned, "tuned-v2"),), (second_tuned,)))
        self.assertEqual(
            plan_experiment(reloaded, outcomes, approvals=approvals,
                            comparison=record["comparison"], export_verified=record["export_verified"]),
            ExperimentPlan("complete", ("compare",)),
        )

    def test_submission_key_is_per_revision_stage_and_exact_version(self):
        second_suite = dataset("suite-two")
        definition = replace(self.definition, suites=(*self.definition.suites, second_suite))
        reordered = replace(definition, suites=tuple(reversed(definition.suites)))
        steps = (self.baseline, self.training, self.tuned, definition.steps_for("baseline")[1],
                 replace(self.baseline, revision_id="revision-2"), replace(self.baseline, dataset=dataset("held-out", "v2")),
                 replace(self.baseline, dataset=replace_manifest(self.baseline.dataset)))
        self.assertEqual(len({SubmitRun(step).idempotency_key for step in steps}), len(steps))
        self.assertEqual(SubmitRun(reordered.steps_for("baseline")[1]).idempotency_key,
                         SubmitRun(self.baseline).idempotency_key)

    def test_invalid_suite_counts_duplicate_versions_and_unbound_outcomes(self):
        suite = self.definition.suites[0]
        for suites in ((), (suite, replace_manifest(suite)), tuple(dataset(f"suite-{i}") for i in range(5))):
            with self.subTest(suites=suites), self.assertRaises(ValueError):
                replace(self.definition, suites=suites)
        foreign_step = StepIdentity("another-revision", "baseline", suite)
        with self.assertRaises(ValueError):
            plan_experiment(self.definition, {foreign_step: RunOutcome("another-run", "succeeded")})
        with self.assertRaises(ValueError):
            plan_experiment(self.definition, {**self.baseline_done, self.training: RunOutcome("base-run", "succeeded")})
