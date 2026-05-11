from __future__ import annotations

from typing import Any,Dict

import joblib
import time
from pathlib import Path
from src.config_loader import ConfigLoader
from src.data.loader import DataLoader
from src.features.engineering import FeatureEngineer
from src.mlops.mlflow_tracker import MLflowTracker
from src.models.builder import ModelBuilder
from src.monitoring.monitor import PredictionMonitor


class TrainingPipeline:
    def __init__(self,cfg=None)-> None:
        self.cfg=cfg or ConfigLoader().load()
        self.data_loader=DataLoader(self.cfg)
        self.feature_engineer=FeatureEngineer(self.cfg)
        self.model_builder=ModelBuilder(self.cfg)
        self.monitor=PredictionMonitor(Path(str(self.cfg.paths.logs_dir)))
        self.tracker=MLflowTracker(self.cfg)

    def run(self,verbose: bool=True,track_with_mlflow: bool=True)-> Dict[str,Any]:
        raw_df=self.data_loader.load_raw_data()
        train_df,test_df=self.feature_engineer.build_train_test_features(raw_df)

        artifacts=self.model_builder.run_full_training(train_df,test_df,verbose=verbose)
        self.save_artifacts(artifacts)

        reference_path=Path(str(self.cfg.paths.models_dir))/'reference_profile.json'
        self.monitor.build_reference_profile(artifacts['split'].x_train,reference_path)
        artifacts['reference_profile_path']=str(reference_path)

        if track_with_mlflow:
            run_id=self.tracker.log_training_run(artifacts)
            artifacts['mlflow_run_id']=run_id

        return artifacts
    
    def save_artifacts(self,artifacts: Dict[str,Any]) -> None:
        models_dir=Path(str(self.cfg.paths.models_dir))
        models_dir.mkdir(parents=True,exist_ok=True)

        def safe_dump(model_obj: Any, target_path: Path) -> Path:
            try:
                joblib.dump(model_obj, target_path)
                return target_path
            except PermissionError:
                # If another process (API/container) has the model file locked on Windows,
                # keep training successful by writing a timestamped artifact.
                fallback = target_path.with_name(f"{target_path.stem}_{int(time.time())}{target_path.suffix}")
                joblib.dump(model_obj, fallback)
                print(f"warning: file locked, saved fallback artifact at {fallback}")
                return fallback

        leaderboard=artifacts['leaderboard']
        leaderboard.to_csv(models_dir/'leaderboard.csv',index=False)

        for name,model in artifacts['models'].items():
            if model is None:
                continue
            safe_dump(model, models_dir / f'candidate_{name}.pkl')

        best_name=artifacts['best_model_name']
        best_model=artifacts['models'].get(best_name)

        if best_model is not None:
            safe_dump(best_model, models_dir / f'best_model_{best_name}.pkl')

            if hasattr(best_model,'named_steps') and 'preprocessor' in best_model.named_steps:
                safe_dump(best_model.named_steps['preprocessor'], models_dir / 'preprocessor_v2.pkl')



if __name__=='__main__':
    pipeline=TrainingPipeline()
    artifacts=pipeline.run(verbose=True,track_with_mlflow=True)
    print("\nTraining complete. Leaderboard:")
    print(artifacts["leaderboard"].to_string(index=False))
    print(f"\nBest model: {artifacts['best_model_name']}")
    print(f"MLflow run id: {artifacts.get('mlflow_run_id')}") 
