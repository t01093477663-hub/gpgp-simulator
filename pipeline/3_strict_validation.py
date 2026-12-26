"""엄격한 검증: 학습에 없던 바람 가중치 / 학습에 없던 20도 해역 블록을 통째로 빼고 예측"""
import pandas as pd,numpy as np
from sklearn.ensemble import RandomForestRegressor as RF
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score,mean_squared_error as mse
d=pd.read_csv('gpgp_ocean_data.csv');X=d[['latitude','longitude_360','current_speed_ms','wind_speed_ms','wind_weight','convergence_index']];y=d.log_density
blk=(d.latitude//10).astype(int)*100+(d.longitude_360//20).astype(int)
for n,g,k in(('바람 가중치 제외',d.wind_weight.astype(str),11),('해역 블록 제외',blk,5)):
    p=np.zeros(len(d))
    for a,b in GroupKFold(k).split(X,y,g): p[b]=RF(100,min_samples_split=5,random_state=0,n_jobs=3).fit(X.iloc[a],y.iloc[a]).predict(X.iloc[b])
    print(n,'RMSE %.3f R2 %.3f'%(mse(y,p)**.5,r2_score(y,p)))
    if k==11: print('  내부(0.2~1.8)만 R2 %.3f'%r2_score(y[d.wind_weight.between(.1,1.9)],p[d.wind_weight.between(.1,1.9)]))
