"""BentoML service that serves the best model of an analysis.

Run it from the src folder:

    AIDA_MODEL_TAG=aida_titanic_dataset:latest bentoml serve service:AIDAService --port 3000

Then send the original values of the predictive variables:

    curl -X POST http://localhost:3000/predict \
         -H "Content-Type: application/json" \
         -d '{"inputs": {"Pclass": 3, "Sex": "female", "Age": 26}}'
"""

import os
import sys

import bentoml
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from serving import PREDICTOR_FILE  # noqa: E402

MODEL_TAG = os.environ.get("AIDA_MODEL_TAG", "aida_model:latest")


@bentoml.service(traffic={"timeout": 60})
class AIDAService:
    """Service with the predictor (encoders, scaler and best model)."""

    model_ref = bentoml.models.BentoModel(MODEL_TAG)

    def __init__(self):
        """Loads the predictor saved in BentoML."""

        self.predictor = joblib.load(self.model_ref.path_of(PREDICTOR_FILE))

    @bentoml.api
    def predict(self, inputs: dict) -> dict:
        """Predicts one row given with the original values.

        Args:
            inputs (dict): Value of each predictive variable.

        Returns:
            dict: Prediction (class, value or cluster) and probabilities.
        """

        return self.predictor.predict(inputs)

    @bentoml.api
    def schema(self) -> dict:
        """Describes the variables the model needs.

        Returns:
            dict: Dataset, task, model and the description of the variables.
        """

        return {
            "dataset": self.predictor.dataset,
            "task": self.predictor.task,
            "model": self.predictor.model_name,
            "variables": self.predictor.schema,
        }
