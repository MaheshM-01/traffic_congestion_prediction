from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import mlflow
import mlflow.sklearn
import pandas as pd
from omegaconf import DictConfig


class MLflowTracker:
    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        self.enabled = "mlflow" in cfg

        self.tracking_uri = ""
        self.experiment_name = "traffic-congestion"
        self.register_model = False
        self.model_name = "traffic-congestion-best-model"

        if self.enabled:
            self.tracking_uri = str(cfg.mlflow.get("tracking_uri", ""))
            self.experiment_name = str(cfg.mlflow.get("experiment_name", "traffic-congestion"))
            self.register_model = bool(cfg.mlflow.get("register_model", False))
            self.model_name = str(cfg.mlflow.get("model_name", "traffic-congestion-best-model"))

    def _safe_param(self, value: Any) -> Any:
        if isinstance(value, (str, int, float, bool)):
            return value
        return str(value)

    def _log_model_params(self) -> None:
        for model_key, section in self.cfg.models.items():
            params = section.get("params", section)
            for param_key, param_val in params.items():
                mlflow.log_param(f"{model_key}.{param_key}", self._safe_param(param_val))

    def log_training_run(self, artifacts: Dict[str, Any]) -> Optional[str]:
        if not self.enabled:
            return None

        if self.tracking_uri:
            mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)

        with mlflow.start_run(run_name="traffic_training") as run:
            mlflow.log_param("project_name", self._safe_param(self.cfg.project.name))
            mlflow.log_param("version", self._safe_param(self.cfg.project.version))
            mlflow.log_param("training_ratio", float(self.cfg.data.train_ratio))

            self._log_model_params()

            for model_name, target_scores in artifacts["scores"].items():
                for target_name, metrics in target_scores.items():
                    for metric_name, metric_value in metrics.items():
                        key = f"{model_name}.{target_name}.{metric_name}".replace(" ", "_")
                        mlflow.log_metric(key, float(metric_value))

            best_name = str(artifacts["best_model_name"])
            mlflow.log_param("best_model", best_name)

            leaderboard = artifacts.get("leaderboard")
            if isinstance(leaderboard, pd.DataFrame):
                leaderboard_path = Path(str(self.cfg.paths.models_dir)) / "leaderboard.csv"
                leaderboard.to_csv(leaderboard_path, index=False)
                mlflow.log_artifact(str(leaderboard_path), artifact_path="reports")

            best_model = artifacts["models"].get(best_name)
            if best_model is not None:
                mlflow.sklearn.log_model(best_model, artifact_path="model")

                if self.register_model:
                    model_uri = f"runs:/{run.info.run_id}/model"
                    try:
                        mlflow.register_model(model_uri=model_uri, name=self.model_name)
                    except Exception as exc:
                        mlflow.log_text(str(exc), artifact_file="registry_warning.txt")

            return run.info.run_id
