"""verl HybridFlow RLVR / GRPO Spec Contracts & Verifiable Reward Compiler (#14).

Pins rollout policy revisions, verifiable reward script SHA-256 (executed inside `linux_sandbox.py`),
KL penalty coefficients, and HybridFlow vLLM/SGLang + FSDP actor settings.
"""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any, Literal

from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt

from .dataset_contracts import NonBlank, Sha256Digest, _Contract

RlAlgorithm = Literal["grpo", "ppo"]
RolloutEngine = Literal["vllm", "sglang", "hf"]


class VerlGrpoRequest(_Contract):
    algorithm: RlAlgorithm = "grpo"
    base_model_repo_id: NonBlank
    base_model_revision: NonBlank
    rollout_engine: RolloutEngine = "vllm"
    group_size: PositiveInt = Field(default=4, ge=2, le=32)
    kl_coef: NonNegativeFloat = 0.01
    learning_rate: PositiveFloat = 1e-6
    max_prompt_length: PositiveInt = 1024
    max_response_length: PositiveInt = 512
    total_steps: PositiveInt = 20
    reward_script_id: NonBlank
    reward_script_sha256: Sha256Digest
    num_gpus: PositiveInt = 1


class CompiledVerlSpec(_Contract):
    spec_sha256: Sha256Digest
    algorithm: RlAlgorithm
    reward_script_sha256: Sha256Digest
    hydra_overrides: tuple[NonBlank, ...]
    config: dict[str, Any]


def compile_verl_spec(req: VerlGrpoRequest) -> CompiledVerlSpec:
    """Compile a deterministic verl HybridFlow GRPO/PPO spec pinned to the reward verifier SHA-256."""
    cfg: dict[str, Any] = {
        "algorithm": {
            "adv_estimator": req.algorithm,
            "kl_ctrl": {"type": "fixed", "kl_coef": req.kl_coef},
        },
        "actor_rollout_ref": {
            "model": {
                "path": req.base_model_repo_id,
                "revision": req.base_model_revision,
                "enable_gradient_checkpointing": True,
            },
            "actor": {
                "optim": {"lr": req.learning_rate},
                "fsdp_config": {"param_offload": False, "optimizer_offload": False},
            },
            "rollout": {
                "name": req.rollout_engine,
                "n": req.group_size,
                "prompt_length": req.max_prompt_length,
                "response_length": req.max_response_length,
            },
        },
        "reward_verifier": {
            "script_id": req.reward_script_id,
            "script_sha256": req.reward_script_sha256,
            "sandbox": "linux_bwrap_no_net",
        },
        "trainer": {
            "total_training_steps": req.total_steps,
            "n_gpus_per_node": req.num_gpus,
            "nnodes": 1,
        },
    }
    overrides = (
        f"algorithm.adv_estimator={req.algorithm}",
        f"algorithm.kl_ctrl.kl_coef={req.kl_coef}",
        f"actor_rollout_ref.model.path={req.base_model_repo_id}",
        f"actor_rollout_ref.rollout.name={req.rollout_engine}",
        f"actor_rollout_ref.rollout.n={req.group_size}",
        f"actor_rollout_ref.actor.optim.lr={req.learning_rate}",
        f"trainer.total_training_steps={req.total_steps}",
        f"trainer.n_gpus_per_node={req.num_gpus}",
    )
    digest = sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return CompiledVerlSpec(
        spec_sha256=digest,
        algorithm=req.algorithm,
        reward_script_sha256=req.reward_script_sha256,
        hydra_overrides=overrides,
        config=cfg,
    )
