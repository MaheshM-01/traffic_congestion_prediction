from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import joblib
import pandas as pd
def top_model_from_leaderboard(leaderboard_path: Path) -> Optional[str]:
    if not leaderboard_path.exists():
        return None
    df=pd.read_csv(leaderboard_path)

    for col in ('model','Model'):
        if col in df.columns and not df.empty:
            return str(df.iloc[0][col])
        
    return None


def resolve_best_model_path(models_dir: Path, preferred_name: Optional[str] = None) -> Tuple[str, Path]:
    models_dir = Path(models_dir)

    if preferred_name:
        preferred_path = models_dir / f"best_model_{preferred_name}.pkl"
        if preferred_path.exists():
            return preferred_name, preferred_path

    lb_model = top_model_from_leaderboard(models_dir / "leaderboard.csv")
    if lb_model:
        lb_path = models_dir / f"best_model_{lb_model}.pkl"
        if lb_path.exists():
            return lb_model, lb_path

    best_candidates: List[Path] = sorted(models_dir.glob("best_model_*.pkl"))
    if best_candidates:
        p = best_candidates[0]
        return p.stem.replace("best_model_", ""), p

    candidate_models: List[Path] = sorted(models_dir.glob("candidate_*.pkl"))
    if candidate_models:
        p = candidate_models[0]
        return p.stem.replace("candidate_", ""), p

    raise FileNotFoundError(f"no model file found in {models_dir}")


def load_best_model(models_dir: Path, preferred_name: Optional[str] = None):
    model_name, model_path = resolve_best_model_path(models_dir, preferred_name)
    model = joblib.load(model_path)
    return model_name, model


def infer_expected_feature_columns(model) -> Optional[List[str]]:
    if hasattr(model, "named_steps"):
        pre = model.named_steps.get("preprocessor")
        if pre is not None and hasattr(pre, "feature_names_in_"):
            return list(pre.feature_names_in_)

    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)

    return None

