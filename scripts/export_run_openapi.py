"""Export the run router's OpenAPI schema without a running controller."""

import json
from pathlib import Path

from fastapi import FastAPI

from modelforge.agent_api import agent_router
from modelforge.compute_install_plan import install_plan_router
from modelforge.compute_inventory import compute_router
from modelforge.compute_workers import ssh_worker_router
from modelforge.deployment_export_api import deployment_export_router
from modelforge.eval_intelligence_api import eval_intelligence_router
from modelforge.experiment_api import experiment_router
from modelforge.job_api import evaluation_router, job_router, training_router
from modelforge.local_recipe_api import local_recipe_router
from modelforge.playground_api import playground_router
from modelforge.runtime_api import runtime_router
from modelforge.scripted_api import scripted_router
from modelforge.synthetic_api import synthetic_router
from modelforge.ssh_enrollment_api import ssh_enrollment_router
from modelforge.ssh_recheck import ssh_recheck_router


PATH = Path(__file__).resolve().parents[1] / "contracts" / "runs.openapi.json"


def build_schema() -> str:
    app = FastAPI(title="ModelForge Run API", version="1.0.0")
    app.include_router(job_router)
    app.include_router(deployment_export_router)
    app.include_router(training_router)
    app.include_router(local_recipe_router)
    app.include_router(playground_router)
    app.include_router(evaluation_router)
    app.include_router(eval_intelligence_router)
    app.include_router(agent_router)
    app.include_router(runtime_router)
    app.include_router(scripted_router)
    app.include_router(synthetic_router)
    app.include_router(experiment_router)
    app.include_router(compute_router)
    app.include_router(install_plan_router)
    app.include_router(ssh_worker_router)
    app.include_router(ssh_recheck_router)
    app.include_router(ssh_enrollment_router)
    return json.dumps(app.openapi(), indent=2, sort_keys=True) + "\n"


def main() -> None:
    PATH.parent.mkdir(exist_ok=True)
    PATH.write_text(build_schema(), encoding="utf-8")


if __name__ == "__main__":
    main()
