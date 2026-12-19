"""Browser onboarding for a public Hub recipe. Credentials and GPU smoke tests stay in the CLI."""

import subprocess
from pathlib import Path
from threading import Lock
from typing import Annotated

from fastapi import APIRouter, HTTPException, Request
from pydantic import StringConstraints

from .dataset_contracts import _Contract
from .local_attempt_host import worker_environment
from .local_recipes import _NAME, _RECIPE_ID, _REVISION
from .sft_jobs import TrainingSetup


class AddLocalRecipe(_Contract):
    model_id: Annotated[str, StringConstraints(min_length=3, max_length=193)]


class AddedLocalRecipe(_Contract):
    recipe_id: str
    model_id: str
    revision: str
    status: str


class BrowserLocalRecipes:
    def __init__(self, setup: TrainingSetup, data_dir: Path):
        self.setup = setup
        self.data_dir = data_dir.absolute()
        self._adding = Lock()

    def add(self, model_id: str) -> AddedLocalRecipe:
        if not _NAME.fullmatch(model_id) or any(
            part.endswith(".") or ".." in part or "--" in part for part in model_id.split("/")
        ):
            raise HTTPException(422, "Enter a Hugging Face model ID in owner/model format.")
        if not self._adding.acquire(blocking=False):
            raise HTTPException(409, "A recipe is already being added. Wait for it to finish.")
        try:
            env = worker_environment()  # No HF_TOKEN, no secret command arguments, no gated requests.
            result = subprocess.run([
                self.setup.command[0], "-P", "-m", "modelforge.local_recipes", "add", model_id,
                "--runtime", str(self.setup.runtime_dir), "--data-dir", str(self.data_dir),
            ], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, timeout=90)
            if result.returncode != 0:
                raise HTTPException(
                    422, "Could not add this model anonymously. Check the model ID and supported format, "
                         "or use the recipe CLI for gated models and detailed errors.",
                )
            for line in reversed(result.stdout.splitlines()):
                pin, state, identity, revision = _parse_result(line)
                if pin:
                    if identity != model_id:
                        break
                    return AddedLocalRecipe(recipe_id=pin, model_id=identity, revision=revision, status=state)
            raise HTTPException(503, "Could not confirm the recipe was added. Run modelforge recipe list to check.")
        except (OSError, subprocess.TimeoutExpired):
            raise HTTPException(503, "Could not finish adding this model. Check the runtime and network.") from None
        finally:
            self._adding.release()


def _parse_result(line: str) -> tuple[str, str, str, str]:
    pin, _, status = line.partition(": ")
    state, _, source = status.partition(" (")
    model, _, revision = source.removesuffix(")").partition("@")
    if not _RECIPE_ID.fullmatch(pin) or state not in ("untested", "works on this machine") or not _REVISION.fullmatch(revision):
        return "", "", "", ""
    return pin, state, model, revision


local_recipe_router = APIRouter(prefix="/api/local-recipes", tags=["local-recipes"])


@local_recipe_router.post("", operation_id="addLocalRecipe", status_code=201)
def add_local_recipe(request: Request, body: AddLocalRecipe) -> AddedLocalRecipe:
    service = getattr(request.app.state, "local_recipes", None)
    if service is None:
        raise HTTPException(503, "Install and configure the local Unsloth runtime before adding Hugging Face models.")
    return service.add(body.model_id)
