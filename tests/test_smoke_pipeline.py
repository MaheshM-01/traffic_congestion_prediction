
from pathlib import Path

import pytest

from src.config_loader import ConfigLoader
from src.data.loader import DataLoader
from src.features.engineering import FeatureEngineer
from src.models.builder import ModelBuilder

@pytest.fixture(scope="session")
def cfg():
    return ConfigLoader().load()

@pytest.fixture(scope="session")
def raw_df(cfg):
    return DataLoader(cfg).load_raw_data()

def test_smoke_config_load(cfg):
    assert cfg.project.name
    assert Path(str(cfg.paths.raw_data)).exists()
    assert 0 < float(cfg.data.train_ratio) < 1

def test_smoke_data_load(cfg, raw_df):
    assert not raw_df.empty
    assert str(cfg.data.date_col) in raw_df.columns

def test_smoke_feature_engineering(cfg,raw_df):
    fe=FeatureEngineer(cfg)
    enriched=fe.add_time_features(raw_df)
    train_df,test_df,cutoff=fe.split_train_test(enriched)
    assert len(train_df)> 0
    assert len(test_df)>0
    assert cutoff is not None

def test_smoke_model_prepare(cfg,raw_df):
    fe=FeatureEngineer(cfg)
    train_df,test_df=fe.build_train_test_features(raw_df)

    builder=ModelBuilder(cfg)
    split=builder.prepare_data_split(train_df,test_df)

    assert split.x_train.shape[0]==split.y_train.shape[0]
    assert split.x_test.shape[0]== split.y_test.shape[0]
    assert list(split.y_train.columns)==list(cfg.targets)

    
