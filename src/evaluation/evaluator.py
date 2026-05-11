# import pandas as pd
# import numpy as np





# print(' all models and their scores: ')
# print(f" {'model':24s} | {'cong_r2':>8} | {'speed_r2':>9} | {'TTI_r2':8} | {'meanr2':>8} | {'rank'}")
# print(f"  {'-'*24}-+-{'-'*8}-+-{'-'*9}-+-{'-'*8}-+-{'-'*8}-+------")
# def model_evaluation_report():
#     leaderboard=[]
#     for name,scores in all_scores.items():
#         c=scores['Congestion Level']['r2']
#         sp=scores['Average Speed']['r2']
#         tt=scores['Travel Time Index']['r2']
#         mean_r2=np.mean([c,sp,tt])
#         leaderboard.append((name,c,sp,tt,mean_r2))

#     leaderboard.sort(key=lambda x: x[2],reverse=True)

#     for rank,row in enumerate(leaderboard,1):
#         medal = "🥇" if rank==1 else "🥈" if rank==2 else "🥉" if rank==3 else f"#{rank}"
#         print(f"  {row[0]:24s} | {row[1]:8.3f} | {row[2]:9.3f} | {row[3]:8.3f} | {row[4]:8.3f} | {medal}")

#     best_model_name = leaderboard[0][0]
#     print(f"\n Best model: {best_model_name}")
#     print(f"   Congestion R² : {leaderboard[0][1]:.3f}")
#     print(f"   Speed R²      : {leaderboard[0][2]:.3f}")
#     print(f"   TTI R²        : {leaderboard[0][3]:.3f}")
#     print(f"   Mean R²       : {leaderboard[0][4]:.3f}")



# # final model evaluation report

# def final_model_evaluation():
#     final_scores=evaluate(y_test,final_pred,f'final model--{best_model_name}')

#     baseline = {
#     'Congestion Level'   : {'r2': 0.964, 'mae': 2.941},
#     'Average Speed'      : {'r2': 0.116, 'mae': 7.997},
#     'Travel Time Index'  : {'r2': 0.758, 'mae': 0.045},
#     }

#     print("\n" + "="*60)
#     print("  IMPROVEMENT vs ORIGINAL BASELINE")
#     print("="*60)
#     print(f"  {'Target':28s} | {'Old R²':>7} | {'New R²':>7} | {'Δ R²':>8}")
#     print(f"  {'-'*28}-+-{'-'*7}-+-{'-'*7}-+-{'-'*8}")
#     for target in self.config.data.target_cols:
#         old = baseline[target]['r2']
#         new = final_scores[target]['r2']
#         delta = new - old
#         flag  = "🟢" if delta > 0.01 else "🟡" if delta >= 0 else "🔴"
#         print(f"  {target:28s} | {old:7.3f} | {new:7.3f} | {delta:+8.3f} {flag}")



# # residual analysis -where does the best model fails
# def residual_analysis():
#     residual_df = test_df[['Date','Area Name','Hour','DayOfWeek','IsRushHour']].copy().reset_index(drop=True)

#     for i, target in enumerate(TARGETS):
#         residual_df[f'{target}_actual'] = y_test.iloc[:, i].values
#         residual_df[f'{target}_pred']   = final_pred[:, i]
#         residual_df[f'{target}_abs_err']= np.abs(y_test.iloc[:, i].values - final_pred[:, i])

#     # ── Debug: check IsRushHour distribution ─────────────────────────────────
#     print("IsRushHour unique values:", residual_df['IsRushHour'].unique())
#     print("Value counts:\n", residual_df['IsRushHour'].value_counts())

#     # ── Error by hour — speed ─────────────────────────────────────────────────
#     print("\nMean Absolute Error by Hour — Average Speed:")
#     hourly = residual_df.groupby('Hour')['Average Speed_abs_err'].mean().sort_values(ascending=False)
#     print(hourly.head(8).to_string())

#     # ── Error by rush hour ────────────────────────────────────────────────────
#     print("\nMAE during Rush Hour vs Non-Rush Hour — Average Speed:")
#     rush = residual_df.groupby('IsRushHour')['Average Speed_abs_err'].mean()
#     rush.index = rush.index.map({0: 'Non-Rush', 1: 'Rush Hour'})
#     print(rush.to_string())

#     # ── Error by area (top 5 worst) ───────────────────────────────────────────
#     print("\nTop 5 Areas with Highest Speed Error:")
#     area_err = residual_df.groupby('Area Name')['Average Speed_abs_err'].mean().sort_values(ascending=False)
#     print(area_err.head(5).to_string())



##2.0

from __future__ import annotations

from typing import Dict,List,Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error

class Evaluator:
    def __init__(self,target_cols: List[str])-> None:
        self.target_cols=list(target_cols)

    @staticmethod
    def mape(y_true: np.ndarray,y_pred: np.ndarray,eps: float=1e-8)-> float:
        return float(np.mean(np.abs((y_true - y_pred)/(np.abs(y_true)+eps)))*100.0)
    
    def evaluate(self,y_true: pd.DataFrame| np.ndarray,
                 y_pred: np.ndarray,
                 model_name: str,timing: float| None= None,
                 verbose:bool= True,)-> Dict[str,Dict[str,float]]:
        y_pred_arr=np.asarray(y_pred)
        if y_pred_arr.ndim==1:
            y_pred_arr=y_pred_arr.reshape(-1,1)

        if verbose:
            t=f' ({timing:.2f}s)' if timing is not None else ""
            print(f"\nmodel: {model_name}{t}")
            print(f"{'target':28s} | {'mae':>8} | {'rmse':>8} | {'r2':>8} | {'mape':>8}")
            print("-" * 60)

        scores: Dict[str,Dict[str,float]]={}

        for i,target in enumerate(self.target_cols):
            yt=y_true.iloc[:,i].values if hasattr(y_true,'iloc') else np.asarray(y_true)[:,i]
            yp=y_pred_arr[:,i]

            mae=float(mean_absolute_error(yt,yp))
            rmse=float(np.sqrt(mean_squared_error(yt,yp)))
            r2=float(r2_score(yt,yp))
            mp=self.mape(yt,yp)

            scores[target]={'mae':mae,'rmse':rmse,'r2':r2,'mape':mp}

            if verbose:
                print(f'{target:28s} | {mae:8.3f} | {rmse:8.3f} | {r2:8.3f} | {mp:8.3f}%')

            
        return scores
    

    def leaderboard(self,all_scores: Mapping[str, Mapping[str,Mapping[str,float]]],
                    rank_target: str='Average Speed',)-> pd.DataFrame:
        rows=[]
        for model_name,scores in all_scores.items():
            row={'model': model_name}
            r2_values=[]

            for target in self.target_cols:
                target_key= target.replace(" ", "_")
                r2_value=float(scores[target]['r2'])
                row[f"{target_key}_R2"] = r2_value
                r2_values.append(r2_value)

            row['Mean_R2']=float(np.mean(r2_values))
            rows.append(row)

        board=pd.DataFrame(rows)
        rank_col=f"{rank_target.replace(' ','_')}_R2"
        if rank_col not in board.columns:
            rank_col = 'Mean_R2'

        return board.sort_values(rank_col,ascending=False).reset_index(drop=True)
    
