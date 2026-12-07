"""Versioned experiment inputs, as saved in a frozen revision."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from .dataset_contracts import _Contract
from .evaluation_contracts import MaxNewTokens
from .experiment_planner import ExperimentMode
from .training_contracts import DatasetVersionRef, Quantization, SftRequest


class ExperimentInputs(_Contract):
    """What a user chose. The training request pins the recipe, training and validation versions, and settings.

    Every suite is evaluated on the base model first, and on the trained adapter after.
    """

    schema_version: Literal[1] = 1
    mode: ExperimentMode
    training: SftRequest
    suites: Annotated[tuple[DatasetVersionRef, ...], Field(min_length=1, max_length=4)]
    max_new_tokens: MaxNewTokens = 256

    @model_validator(mode="after")
    def check_suites(self) -> Self:
        if len({(suite.dataset_id, suite.version_id) for suite in self.suites}) != len(self.suites):
            raise ValueError("Evaluation suite versions must be distinct")
        return self


class SavedDefinition(_Contract):
    """A revision's saved definition: the inputs and the values resolved from them when it was created."""

    schema_version: Literal[1] = 1
    inputs: ExperimentInputs
    # The training run's quantization, so the base model is evaluated the way the adapter will be.
    baseline_quantization: Quantization
