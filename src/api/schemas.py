
from __future__ import annotations

from typing import Any,Dict,List,Optional

from pydantic import BaseModel,Field,field_validator, ConfigDict

class PredictRequest(BaseModel):
    rows: List[Dict[str,Any]]=Field(...,description='Feature-read rows')
    check_drift: bool=Field(default=False,description='Enable simple drift check')

    @field_validator('rows')
    @classmethod
    def validate_rows(cls,rows:List[Dict[str,Any]])-> List[Dict[str,Any]]:
        if not rows:
            raise ValueError('rows cannot be empty')
        
        return rows
    

class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name:str
    predictions: List[Dict[str,float]]
    drift: Optional[Dict[str,Any]]=None

    
