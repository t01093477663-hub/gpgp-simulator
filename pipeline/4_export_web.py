"""웹 페이지(index.html)가 읽는 web-data.js 생성. 작업 폴더에 field.npz, ne_50m_land.geojson 필요"""
import sys,json,os
R=os.path.abspath(os.path.join(os.path.dirname(__file__),'..'));sys.path.insert(0,R)
import numpy as np,pandas as pd,model
from shapely.geometry import shape,box
from shapely.affinity import translate
d=model.load();rf=model.train(d);P=[];K=[]
for i in range(11):
    w=round(i*.2,1);g=model.predict(rf,d,w);P.append((g.log_pred*1000).round().astype(int).tolist());K.append(model.summary(g,w));print(w,{k:v and round(v,2) for k,v in K[-1].items()})
F=np.load('field.npz');q=lambda a:(np.asarray(a)*1000).round().astype(int).ravel().tolist()
land=[]
for f in json.load(open('ne_50m_land.geojson'))['features']:
    s=shape(f['geometry']).buffer(0)
    for dx in(0,360):
        c=translate(s,dx).intersection(box(112,-6,268,66)).simplify(.12)
        for p in getattr(c,'geoms',[c]):
            if p.geom_type=='Polygon' and p.area>.08: land.append([round(v,1) for xy in p.exterior.coords for v in xy])
o=pd.read_csv(R+'/data/obs_compare.csv')
out=dict(cells=[[int(a),int(b),int(c),int(z)] for a,b,c,z in zip(g.latitude,g.longitude_360,g.area_km2,g.gpgp_zone)],pred=P,kpi=K,micro=[round(k['micro'],3) for k in K],
 U=q(F['U']),V=q(F['V']),UE=q(F['UE']),VE=q(F['VE']),K=np.clip(F['E']/2*6*86400*.5,300,4000).round().astype(int).ravel().tolist(),sea=''.join(map(str,F['sea'].astype(int).ravel())),
 land=land,obs=o.values.tolist(),meta=model.META,routes=model.ROUTES,scores=pd.read_csv(R+'/data/model_scores.csv').values.tolist())
open(R+'/web-data.js','w').write('const D='+json.dumps(out,ensure_ascii=False,separators=(',',':'))+';');print(os.path.getsize(R+'/web-data.js'),len(land))
