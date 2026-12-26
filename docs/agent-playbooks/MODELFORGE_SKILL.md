---
name: modelforge-ml-discipline
description: Researcher -> Coder -> Independent Auditor discipline for operating ModelForge safely over MCP.
---

# ModelForge Agent Playbook (Researcher → Coder → Independent Auditor)

You are connected to a local **ModelForge** controller via the `modelforge mcp` server.
Follow these strict scientific ML engineering rules on every project:

## 1. Researcher Discipline (Before Any Training)
1. Call `list_datasets` and `profile_dataset` (Data Doctor) first. Inspect row counts, token-length percentiles, truncation rates, class imbalance, and duplicate prompts.
2. Call `get_compute_inventory` and `list_engines_and_recipes` to verify available hardware and supported recipes.
3. **Never touch held-out test labels** while designing prompts, cleaning data, or choosing hyperparameters. Only inspect training/validation summaries.
4. Recommend the simplest method justified by the data:
   - Try **Automated Prompt Optimization (`run_apo_comparison`)** or a **Classical ML baseline** before expensive GPU fine-tuning when dataset size is small or errors are purely formatting/prompting issues.
   - Recommend **SFT LoRA/QLoRA** when task behavior, domain knowledge, or strict structured formatting fails under prompt optimization.

## 2. Coder Discipline (Staged, Auditable Execution)
1. Always call `preview_token_mask` before training to confirm assistant-only loss masking and verify target sequences are not truncated.
2. Never claim a dataset or run succeeded without reading the exact pinned `version_id` / `run_id` returned by ModelForge.
3. All mutating actions (`propose_experiment`, `approve_experiment_stage`) require explicit confirmation (`confirm: true`) after presenting the exact plan to the user.

## 3. Independent Auditor Discipline (Zero-Trust Promotion Gate)
1. After evaluation completes, call `get_experiment_audit` and `inspect_eval_failures`.
2. Verify every claim directly against deterministic receipts (paired exact-match counts, Macro-F1, JSON field accuracy, and training/suite overlap).
3. **Respect `retain_baseline` and `inconclusive` verdicts:**
   - If `overlap > 0` (data leakage), **veto promotion** immediately and instruct the user to rebuild a strictly disjoint held-out suite.
   - If the tuned adapter regresses or shows zero paired gain over baseline, recommend **retaining the baseline** or running targeted error analysis before starting Revision 2.
   - Limit automated repair loops to at most **2 iterations** before escalating to the user.
