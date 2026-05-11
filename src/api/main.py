from __future__ import annotations

from pathlib import Path
from typing import Dict,List,Optional
import pandas as pd
import numpy as np
from fastapi import FastAPI,HTTPException
from src.api.schemas import PredictRequest,PredictResponse
from src.api.model_store import infer_expected_feature_columns,load_best_model
from src.monitoring.monitor import PredictionMonitor
from src.config_loader import ConfigLoader

app=FastAPI(title='traffic congestion prediction ',version='1.0.0')

@app.on_event('startup')
def startup_event()->None:
    cfg=ConfigLoader().load()
    models_dir=Path(str(cfg.paths.models_dir))

    preferred_name=str(cfg.api.get('model_name','')).replace('best_model_','')
    preferred_name=preferred_name if preferred_name else None

    model_name,model=load_best_model(models_dir=models_dir,preferred_name=preferred_name)
    expected_cols=infer_expected_feature_columns(model)
    

    app.state.cfg=cfg
    app.state.model=model
    app.state.model_name=model_name
    app.state.target_cols=list(cfg.targets)
    app.state.expected_cols=expected_cols
    app.state.monitor=PredictionMonitor(Path(str(cfg.paths.logs_dir)))


@app.get('/health')
def health()->Dict[str,str]:
    return {'status':'ok','model':app.state.model_name}

@app.post('/predict',response_model=PredictResponse)
def predict(payload: PredictRequest)-> PredictResponse:
    df=pd.DataFrame(payload.rows)
    if df.empty:
        raise HTTPException(status_code=400,detail='rows produced an empty dataframe')
    
    expected_cols: Optional[List[str]]=app.state.expected_cols

    if expected_cols:
        missing=[c for c in expected_cols if c not in df.columns]
        if missing:
            raise HTTPException(status_code=400,detail={'message':'missing required feature columns',
                                                        'missing_columns':missing,},)
        
        x=df[expected_cols].copy()
    else:
        x=df.copy()


    pred=app.state.model.predict(x)
    pred_arr=np.array(pred)
    if pred_arr.ndim==1:
        pred_arr=pred_arr.reshape(-1,1)

    target_cols=list(app.state.target_cols)
    if pred_arr.shape[1]!=len(target_cols):
        target_cols=[f'target_{i+1}' for i in range(pred_arr.shape[1])]

    pred_df=pd.DataFrame(pred_arr,columns=target_cols)

    app.state.monitor.log_predictions(features_df=x,predictions_df=pred_df,model_name=app.state.model_name)
    
    drift=None
    if payload.check_drift:
        reference_profile=Path(str(app.state.cfg.paths.models_dir))/'reference_profile.json'
        if reference_profile.exists():
            drift=app.state.monitor.simple_drift(x,reference_profile)

        else:
            drift={'status':'reference_profile_missing','drifted_columns':[]}

    result=[{k: float(v) for k,v in row.items()} for row in pred_df.to_dict(orient='records')]
    return PredictResponse(model_name=app.state.model_name,predictions=result,drift=drift)
