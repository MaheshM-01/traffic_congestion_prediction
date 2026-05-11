
# # from pathlib import Path
# # from omegaconf import OmegaConf, DictConfig

# # _Root =Path(__file__).resolve().parent.parent

# # class ConfigLoader:
# #     def __init__(self, config_path: str = None):
# #         if config_path is None:
# #             config_path = _Root/'config'/'config.yaml'
# #             self.config=OmegaConf.load(config_path)

# #     def load_config(self )->DictConfig:

# #         cfg=OmegaConf.load(_Root/self.config_path)


# #         cfg.paths.raw_data= str(_Root/cfg.paths.raw_data)
# #         cfg.paths.processed_dir = str(_Root/cfg.paths.processed_dir)
# #         cfg.paths.models_dir = str(_Root/cfg.paths.models_dir)
# #         cfg.paths.logs_dir = str(_Root/cfg.paths.logs_dir)

# #         return cfg
    

# #     def get_root()-> Path:
# #         return _Root
    


# from pathlib import Path
# from omegaconf import OmegaConf, DictConfig


# _Root =Path(__file__).resolve().parent.parent

# class ConfigLoader:
#     def __init__(self, config_path: str = None):
#         if config_path is None:
#             config_path = _Root/'config'/'config.yaml'
#             self.config=OmegaConf.load(config_path)

#     def load_config(self )->DictConfig:

#         cfg=OmegaConf.load(_Root/self.config_path)


#         cfg.paths.raw_data= str(_Root/cfg.paths.raw_data)
#         cfg.paths.processed_dir = str(_Root/cfg.paths.processed_dir)
#         cfg.paths.models_dir = str(_Root/cfg.paths.models_dir)
#         cfg.paths.logs_dir = str(_Root/cfg.paths.logs_dir)

#         return cfg
    

#     def get_root()-> Path:
#         return _Root
    



# 2.0

from __future__ import annotations
from pathlib import Path
from typing import Iterable,Optional,Union

from omegaconf import DictConfig, OmegaConf

class ConfigError(ValueError):
    "rised when the configuration file is invalid or not found"

class ConfigLoader:
    def __init__(self,config_path: Optional[Union[str,Path]]=None)-> None:
        root=self.get_root()
        self.config_path=Path(config_path)if config_path else root/'config'/'config.yaml'
        self.config_path=self.config_path.resolve()

    @staticmethod
    def get_root()-> Path:
        return Path(__file__).resolve().parent.parent

    def load(self)-> DictConfig:
        if not self.config_path.exists():
            raise FileNotFoundError(f' config file not found at : {self.config_path}')
        
        cfg=OmegaConf.load(self.config_path)
        self._validate(cfg)
        cfg=self._resolve_paths(cfg)
        return cfg

    def _validate(self,cfg: DictConfig)-> None:
        self._ensure_keys(cfg,('paths','data','features','targets','models','evaluation'),
                          'root',)
        self._ensure_keys(cfg.paths,('raw_data','processed_data','models_dir','logs_dir'),'paths',)
        self._ensure_keys(cfg.data,('date_col','timezone','train_ratio','group_cols'),'data',)
        self._ensure_keys(cfg.features,('lag_days','rolling_windows','rush_hours','cyclical_cols'),'features',)
        self._ensure_keys(cfg.models,('xgboost','random_forest','lightgbm','extra_trees','gradient_boosting'),'models',)

        if not cfg.targets:
            raise ConfigError('targets cannot be empty')
        
        ratio=float(cfg.data.train_ratio)
        if not (0.0<ratio<1.0):
            raise ConfigError('data.train_ratio must be between 0 and 1')
        
        for model_key in ('xgboost','random_forest','lightgbm','extra_trees','gradient_boosting'):
            if "params" not in cfg.models[model_key]:
                raise ConfigError(f' models.{model_key}.params is missing in config file')
            
    def _resolve_paths(self,cfg: DictConfig)-> DictConfig:
        root=self.get_root()

        for key in ('raw_data','processed_data','models_dir','logs_dir'):
            raw_path=Path(str(cfg.paths[key]))
            abs_path=raw_path if raw_path.is_absolute() else (root/raw_path).resolve()
            cfg.paths[key]=str(abs_path)

        for key in ('processed_data','models_dir','logs_dir'):
            Path(str(cfg.paths[key])).mkdir(parents=True,exist_ok=True)


        raw_data_path=Path(str(cfg.paths.raw_data))
        if not raw_data_path.exists():
            raise FileNotFoundError(f' raw data not found at : {raw_data_path}')
        
        return cfg
    @staticmethod
    def _ensure_keys(container: DictConfig,keys: Iterable[str],section_name: str)-> None:
        missing= [key for key in keys if key not in container]
        if missing:
            raise ConfigError(f' missing keys in {section_name} : {missing}')
        
