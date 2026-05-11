# import numpy as np
# import pandas as pd
# from omegaconf import DictConfig

# class FeatureEngineering:
#     def __init__(self,cfg:DictConfig,df:pd.DataFrame)-> pd.DataFrame:
#         self.config=cfg
#         self.df=df

#     def type_1_FE(self)-> pd.DataFrame:
#         self.df=self.df.copy()
#         date=self.df[self.config.data.date_col]

#         self.df['Hour']=date.dt.hour
#         self.df['DayOfWeek']=date.dt.dayofweek
#         self.df['Month']=date.dt.month
#         self.df['DayOfMonth']=date.dt.day
#         self.df['Quarter']=date.dt.quarter
#         self.df['WeekOfYear']=date.dt.isocalendar().week.astype(int)
#         self.df['year']=date.dt.year

#         self.df['IsWeekend']=(self.df['DayOfWeek']>=5).astype(int)
#         self.df['IsMonday']=(self.df['DayOfWeek']==0).astype(int)
#         self.df['IsFriday']=(self.df['DayOfWeek']==4).astype(int)

#         self.df['IsRushHour']=self.df['Hour'].isin(self.config.features.rush_hours).astype(int)

#         season_map={3:'Summer',4: 'Summer',5:'Summer',6: "Monsoon",7: 'Monsoon',8:'Monsoon',9: 'Monsoon',10:'PostMonsoon',11:'PostMonsoon'}
#         self.df['Season']=self.df['Month'].map(season_map).fillna('Winter')

#         for cycle in self.config.features.cyclical_cols:
#             col=cycle.col
#             period=cycle.period
#             self.df[f'{col}_sin']=np.sin(2*np.pi*self.df[col]/period)
#             self.df[f'{col}_cos']=np.cos(2*np.pi*self.df[col]/period)

#         print(f' type 1 features created, shape: {self.df.shape}')
#         return self.df
    

#     #type 2 FE
#     def  type_2_FE(self,df:pd.DataFrame)->pd.DataFrame:
#         groups=list(self.config.data.group_cols)
#         date_col=self.config.data.date_col

#         self.df=self.df.short_values(groups+[date_col]).copy()

#         for lag in self.config.features.lag_days:
#             self.df[f'Congestion_lag_{lag}d']=(self.df.groupby(groups)['Congestion Level'].shift(lag))

#         for window in self.config.features.rolling_windows:
#             shifted=self.df.groupby(groups)['Congestion Level'].shift(1)
#             self.df[f'Congestion_roll_mean_{window}d']=(shifted.groupby(self.df[g] for g in groups)).transform(lambda x: x.rolling(window,min_periods=1).mean())
#             self.df[f'Congestion_roll_std_{window}d']=(
#                 shifted.groupby([self.df[g]for g in groups]).transform(lambda x: x.rolling(window,min_periods=1).std().fillna(0))

#             )

#             self.df['cong_x_rushhour']=self.df['Congestion Level']* self.df['IsRushHour']
#             self.df['cong_x_weekend']=self.df['Congestion Level'] * self.df['IsWeekend']
#             self.df['Cong_x_hour']=self.df['Congestion Level']

#             print(f' type 2 FE done | shape: {self.df.shape}')
#             return self.df
        



##2.0

from __future__ import annotations
from typing import List,Tuple

import numpy as np
import pandas as pd
from omegaconf import DictConfig


class FeatureEngineer:
    
    def __init__(self,cfg: DictConfig)-> None:
        self.cfg=cfg
        self.date_col=str(cfg.data.date_col)
        self.group_cols=list(cfg.data.group_cols)

    def add_time_features(self,df:pd.DataFrame)-> pd.DataFrame:
        self._require_columns(df,[self.date_col])
        out=df.copy()
        date=pd.to_datetime(out[self.date_col],errors='coerce')

        out['Hour']=date.dt.hour
        out["DayOfWeek"] = date.dt.dayofweek
        out["DayOfMonth"] = date.dt.day
        out["Month"] = date.dt.month
        out["Quarter"] = date.dt.quarter
        out["WeekOfYear"] = date.dt.isocalendar().week.astype("Int64")
        out["Year"] = date.dt.year

        out["IsWeekend"] = (out["DayOfWeek"] >= 5).astype(int)
        out["IsMonday"] = (out["DayOfWeek"] == 0).astype(int)
        out["IsFriday"] = (out["DayOfWeek"] == 4).astype(int)
        out["IsRushHour"] = out["Hour"].isin(list(self.cfg.features.rush_hours)).astype(int)

        season_map = {
            3: "Summer",
            4: "Summer",
            5: "Summer",
            6: "Monsoon",
            7: "Monsoon",
            8: "Monsoon",
            9: "Monsoon",
            10: "PostMonsoon",
            11: "PostMonsoon",
        }
        out["Season"] = out["Month"].map(season_map).fillna("Winter")

        for cycle in self.cfg.features.cyclical_cols:
            col=str(cycle['col'])
            period=float(cycle['period'])
            if col in out.columns:
                values=out[col].astype(float)
                out[f'{col}_sin']=np.sin(2.0 * np.pi * values/period)
                out[f'{col}_cos']=np.cos(2.0 * np.pi * values/period)
        return out
    
    # chronological split
    def split_train_test(self,df:pd.DataFrame)-> Tuple[pd.DataFrame,pd.DataFrame,object]:

        sorted_df=df.sort_values(self.group_cols+[self.date_col]).reset_index(drop=True)

        unique_dates=np.array(sorted(sorted_df[self.date_col].dropna().unique()))
        if len(unique_dates)<2:
            raise ValueError('need at least 2 unique dates for chronological split')
        
        ratio=float(self.cfg.data.train_ratio)
        cutoff_idx=int(len(unique_dates)*ratio)
        cutoff_idx=min(max(cutoff_idx,1),len(unique_dates)-1)
        cutoff_date=unique_dates[cutoff_idx]

        train_df=sorted_df[sorted_df[self.date_col]<cutoff_date].copy()
        test_df=sorted_df[sorted_df[self.date_col]>=cutoff_date].copy()

        return train_df,test_df,cutoff_date
    

# type 2   FE
    def add_congestion_lag_rolling_features(self,data: pd.DataFrame)->pd.DataFrame:
        required=self.group_cols+[self.date_col,'Congestion Level']
        self._require_columns(data,required)
        out=data.sort_values(self.group_cols+[self.date_col]).copy()

        for lag in self.cfg.features.lag_days:
            lag_int=int(lag)
            out[f'congestion_lag_{lag_int}d']=out.groupby(self.group_cols)['Congestion Level'].shift(lag_int)

        for window in self.cfg.features.rolling_windows:
            window_int=int(window)
            shifted=out.groupby(self.group_cols)['Congestion Level'].shift(1)

            out[f'congestion_roll_mean_{window_int}d']=(
                shifted.groupby([out[g] for g in self.group_cols]).transform(lambda x: x.rolling(window_int,min_periods=1).mean())
            )

            out[f'congestion_roll_std_{window_int}d']=(
                shifted.groupby([out[g] for g in self.group_cols]).transform(
                    lambda x: x.rolling(window_int,min_periods=1).std().fillna(0.0)
                )
            )

        return out
    
    def add_speed_features(
            self,data: pd.DataFrame,target_col: str='Average Speed',
            include_congestion_interactions: bool=True,
    )-> pd.DataFrame:
        required=self.group_cols+[target_col]
        self._require_columns(data,required)

        out=data.sort_values(self.group_cols + [self.date_col]).copy()

        for lag in self.cfg.features.lag_days:
            lag_int=int(lag)
            out[f'speed_lag_{lag_int}d']=out.groupby(self.group_cols)[target_col].shift(lag_int)

        for window in self.cfg.features.rolling_windows:
            window_int=int(window)
            shifted=out.groupby(self.group_cols)[target_col].shift(1)
            out[f'speed_roll_mean_{window_int}d']=(
                shifted.groupby([out[g] for g in self.group_cols]).transform(
                    lambda x: x.rolling(window_int,min_periods=1).mean()
                )
            )

            out[f'speed_roll_std_{window_int}d']=(
                shifted.groupby([out[g] for g in self.group_cols]).transform(
                    lambda x: x.rolling(window_int,min_periods=1).std().fillna(0.0)
                )
            )



        if include_congestion_interactions:
            self._require_columns(out,['Congestion Level','IsRushHour','IsWeekend','Hour'])
            out['cong_x_rushhour']=out['Congestion Level']* out['IsRushHour']
            out['cong_x_weekend']=out['Congestion Level']* out['IsWeekend']
            out['cong_x_hour']=out['Congestion Level']* out['Hour']

        return out
    
    def build_train_test_features(
            self,df:pd.DataFrame,drop_train_lag_na: bool =True,
            include_congestion_interactions: bool=True,
        )-> Tuple[pd.DataFrame,pd.DataFrame]:
        
        enriched=self.add_time_features(df)
        train_df,test_df, _ =self.split_train_test(enriched)

        train_df=self.add_congestion_lag_rolling_features(train_df)
        test_df=self.add_congestion_lag_rolling_features(test_df)

        train_df=self.add_speed_features(train_df,include_congestion_interactions=include_congestion_interactions)
        test_df=self.add_speed_features(test_df,include_congestion_interactions=include_congestion_interactions)

        if drop_train_lag_na:
            lag_cols=[f'congestion_lag_{int(lag_day)}d' for lag_day in self.cfg.features.lag_days]
            lag_cols=[col for col in lag_cols if col in train_df.columns]
            train_df=train_df.dropna(subset=lag_cols).reset_index(drop=True)

        return train_df,test_df
    
    @staticmethod
    def _require_columns(df: pd.DataFrame,cols: List[str])-> None:
        missing=[c for c in cols if c not in df.columns]
        if missing:
            raise KeyError(f' missing columns for feature engineering: {missing}')
        
