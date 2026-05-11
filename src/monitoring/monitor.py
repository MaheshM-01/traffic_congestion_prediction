from __future__ import annotations

import json
import uuid
from datetime import datetime,timezone
from pathlib import Path
from typing import Any,Dict
import numpy as np
import pandas as pd

class PredictionMonitor:
    def __init__(self,logs_dir: Path)-> None:
        self.logs_dir=Path(logs_dir)
        self.logs_dir.mkdir(parents=True,exist_ok=True)
        self.pred_log_file=self.logs_dir/'prediction_logs.csv'
        
    def build_reference_profile(self,reference_df: pd.DataFrame,output_path: Path)-> Dict[str,Any]:
        numeric_df= reference_df.select_dtypes(include=[np.number]).copy()

        profile: Dict[str,Any]={
            'generated_at_utc': datetime.now(timezone.utc).isoformat(),
            'columns': {},

        }

        for col in numeric_df.columns:
            s=numeric_df[col].dropna()
            if s.empty:
                continue
            profile['columns'][col]={
                'mean': float(s.mean()),
                'std': float(s.std(ddof=0)),
                'min': float(s.min()),
                'max': float(s.max()),
            }

        output_path=Path(output_path)
        output_path.parent.mkdir(parents=True,exist_ok=True)
        output_path.write_text(json.dumps(profile,indent=2),encoding='utf-8')
        return profile

    def simple_drift(
            self,current_df:pd.DataFrame,
            reference_profile_path: Path,
            z_threshold: float=3.0,


    )-> Dict[str,Any]:
        ref_path=Path(reference_profile_path)
        if not ref_path.exists():
            return {'status': 'reference_profile_missing','drifted_columns': []}
        
        profile=json.loads(ref_path.read_text(encoding='utf-8'))
        current_num=current_df.select_dtypes(include=[np.number])

        drifted=[]
        checked=[]

        for col,stats in profile.get('columns',{}).items():
            if col not in current_num.columns:
                continue

            series=current_num[col].dropna()
            if series.empty:
                continue

            cur_mean=float(series.mean())
            ref_mean=float(stats['mean'])
            ref_std=float(stats['std'])
            z_score=abs(cur_mean-ref_mean)/(ref_std + 1e-8)

            checked.append({'columns': col,'z_score':round(z_score,4)})
            if z_score > z_threshold:
                drifted.append({'columns': col,'z_score':round(z_score,4)})


        return {
            'status': 'ok',
            'z_threshold': z_threshold,
            'drift_detected': len(drifted)>0,
            'drifted_columns': drifted,
            'checked_columns': checked,
        }
    def log_predictions(self,features_df: pd.DataFrame,predictions_df: pd.DataFrame,model_name:str)-> None:
        payload=pd.concat(
            [
                features_df.reset_index(drop=True),
                predictions_df.add_prefix('pred_').reset_index(drop=True),

            ],
            axis=1
        )

        payload.insert(0,'request_id',str(uuid.uuid4()))
        payload.insert(1,'timestamp_utc',datetime.now(timezone.utc).isoformat())
        payload.insert(2,'model_name',model_name)

        header=not self.pred_log_file.exists()
        payload.to_csv(self.pred_log_file,mode='a',index=False,header=header)
