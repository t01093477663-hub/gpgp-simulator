"""Orange3에서 고른 Random Forest와 같은 설정으로 학습하고, 시나리오별 예측값을 계산한다.
app.py(Streamlit)와 pipeline/4_export_web.py(웹 페이지용 데이터)가 함께 쓴다."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).parent
FEATURES = ["latitude", "longitude_360", "current_speed_ms", "wind_speed_ms", "wind_weight", "convergence_index"]
META = json.loads((ROOT / "data/meta.json").read_text(encoding="utf-8"))
ROUTES = json.loads((ROOT / "data/routes.json").read_text(encoding="utf-8"))
SCENARIO = pd.read_csv(ROOT / "data/scenario_summary.csv")


def load():
    return pd.read_csv(ROOT / "gpgp_ocean_data.csv")


def train(data):
    # Orange3 Random Forest 위젯 설정: 트리 100개, 5개 미만이면 분할 중지, 난수 고정
    rf = RandomForestRegressor(n_estimators=100, min_samples_split=5, random_state=0, n_jobs=-1)
    return rf.fit(data[FEATURES], data["log_density"])


def predict(rf, data, wind, outflow=300):
    """바람 가중치(0~2)와 연간 유출량(만 톤)에 따른 격자별 예측 밀도(kg/km²)"""
    g = data[data.wind_weight == 1.0].copy()
    g["convergence_index"] *= wind
    g["wind_weight"] = wind
    g["log_pred"] = rf.predict(g[FEATURES])
    g["density"] = (10 ** g["log_pred"] - 0.1).clip(lower=0) * outflow / META["base_outflow"]
    return g


def summary(g, wind, outflow=300):
    """GPGP 해역의 총 중량, 미세플라스틱 비율, 수렴 확률, 집적 면적"""
    z = g[g.gpgp_zone == 1]
    kg = (z.density * z.area_km2).sum()
    hot = g[(g.density >= META["zone_threshold"]) & (g.longitude_360 >= 190) & (g.latitude > 20)]
    m = hot.density * hot.area_km2
    ok = len(hot) > 0
    return dict(
        mass_t=kg / 1000,
        prob=100 * kg / (outflow / META["base_outflow"]) / META["cal_kg"] / META["years"],
        micro=float(np.interp(wind, SCENARIO.wind_weight, SCENARIO.micro_pct)),
        area=float(hot.area_km2.sum()),
        lat=float((hot.latitude * m).sum() / m.sum()) if ok else None,
        lon=float((hot.longitude_360 * m).sum() / m.sum()) if ok else None,
    )
