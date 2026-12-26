"""북태평양 해양 플라스틱 집적 예측 시뮬레이터 (Streamlit)
실행: streamlit run app.py"""
import folium
import pandas as pd
import streamlit as st
from branca.colormap import LinearColormap
from streamlit_folium import st_folium

import model

st.set_page_config(page_title="북태평양 플라스틱 집적 시뮬레이터", layout="wide")


@st.cache_resource(show_spinner="AI 모델을 학습하는 중입니다")
def get_model():
    data = model.load()
    return data, model.train(data)


data, rf = get_model()

# 사이드바 컨트롤러
st.sidebar.header("조건 바꾸기")
outflow = st.sidebar.slider("동아시아 유출 플라스틱 양(만 톤/년)", 50, 600, 300, 10)
wind = st.sidebar.slider("에크만 수송 바람 세기 가중치", 0.0, 2.0, 1.0, 0.2, help="1이 실제 바람, 0은 에크만 수송이 없는 경우")
show_currents = st.sidebar.checkbox("4대 해류", True)
show_paths = st.sidebar.checkbox("유출지에서 GPGP까지 대표 경로", True)
show_obs = st.sidebar.checkbox("NOAA 실제 관측 지점", False)

pred = model.predict(rf, data, wind, outflow)
now = model.summary(pred, wind, outflow)
ref = model.summary(model.predict(rf, data, 1.0, 300), 1.0, 300)


def diff(key, digits=1, unit=1):
    return round((now[key] - ref[key]) / unit, digits) + 0.0


st.title("북태평양 플라스틱 집적 시뮬레이터")
st.write("동아시아에서 나온 플라스틱이 해류와 바람을 타고 어디에 모이는지 AI로 예측합니다.")

a, b, c, d = st.columns(4)
a.metric("GPGP 해역 예상 총 중량", f"{now['mass_t'] / 1e4:.2f}만 톤", f"{diff('mass_t', 2, 1e4):+.2f}만 톤", delta_color="inverse")
b.metric("중심부 수렴 확률", f"{now['prob']:.1f}%", f"{diff('prob'):+.1f}%p", delta_color="inverse")
c.metric("미세플라스틱 비율(무게)", f"{now['micro']:.1f}%", f"{diff('micro'):+.1f}%p", delta_color="inverse")
d.metric("집적 영역 넓이(30 kg/km² 이상)", f"{now['area'] / 1e4:.0f}만 km²")
st.caption("증감은 기준 조건(유출 300만 톤, 바람 가중치 1)과 비교한 값입니다.")

# 인터랙티브 지도
cmap = LinearColormap(["#2c7f94", "#d69e54", "#ff6b4a", "#a3150a"], vmin=1, vmax=120, caption="AI 예측 밀도(kg/km²)")
m = folium.Map(location=[30, 190], zoom_start=3, tiles="OpenStreetMap", min_zoom=2)
cells = [
    dict(type="Feature", properties=dict(d=round(r.density, 1), c=cmap(min(r.density, 120))),
         geometry=dict(type="Polygon", coordinates=[[[r.longitude_360 + i, r.latitude + j] for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]]))
    for r in pred[pred.density >= 2].itertuples()
]
if cells:
    folium.GeoJson(
        dict(type="FeatureCollection", features=cells),
        style_function=lambda f: dict(fillColor=f["properties"]["c"], fillOpacity=0.55, weight=0),
        tooltip=folium.GeoJsonTooltip(["d"], aliases=["예측 밀도(kg/km²)"]),
    ).add_to(m)
if show_currents:
    for q in model.ROUTES["currents"]:
        folium.PolyLine([(y, x) for x, y in q["pts"]], color="#0b4a5c", weight=5, opacity=0.8,
                        tooltip=f"{q['name']}: 평균 {q['speed']} m/s").add_to(m)
if show_paths:
    for q in model.ROUTES["paths"]:
        folium.PolyLine([(y, x) for x, y in q["pts"]], color="#7a3b8f", weight=2, dash_array="6",
                        tooltip=f"{q['name']}에서 GPGP까지 보통 {q['med']}년").add_to(m)
        folium.CircleMarker((q["lat"], q["lon"]), radius=3 + (q["w"] * outflow / 300) ** 0.5 / 1.5, color="#7a3b8f", fill=True,
                            tooltip=f"{q['name']}: 연 {q['w'] * outflow / 300:.0f}만 톤").add_to(m)
if show_obs:
    for r in pd.read_csv(model.ROOT / "data/obs_compare.csv").itertuples():
        folium.CircleMarker((r.latitude, r.longitude), radius=3, color="#222", weight=1,
                            tooltip=f"관측 중앙값 {r.median:.3g}개/m³ ({r.size}건)").add_to(m)
if now["area"]:
    folium.Circle((now["lat"], now["lon"]), radius=(now["area"] / 3.14159) ** 0.5 * 1000,
                  color=cmap(min(now["mass_t"] / 79000 * 50, 120)), weight=3, fill=True, fill_opacity=0.15,
                  tooltip=f"GPGP 예측 집적 영역: {now['area'] / 1e4:.0f}만 km²").add_to(m)
else:
    st.info("이 조건에서는 30 kg/km² 이상으로 모이는 영역이 없습니다.")
st_folium(m, height=520, use_container_width=True, returned_objects=[])
st.markdown(
    '<div style="display:flex;gap:10px;align-items:center;font-size:14px">AI 예측 밀도 1'
    '<div style="height:12px;flex:0 1 260px;background:linear-gradient(90deg,#2c7f94,#d69e54,#ff6b4a,#a3150a)"></div>120 kg/km² 이상</div>',
    unsafe_allow_html=True,
)

left, right = st.columns(2)
with left:
    st.subheader("지구과학 원리")
    st.markdown(
        "- **에크만 수송**: 북반구에서 표층 해수는 전향력 때문에 바람의 오른쪽 90° 방향으로 옮겨집니다.\n"
        "- **수렴**: 편서풍은 물을 남쪽으로, 무역풍은 북쪽으로 보내 아열대 해역 가운데로 모읍니다.\n"
        "- **아열대 환류**: 높아진 해수면의 수압경도력과 전향력이 균형을 이루어 시계 방향으로 돕니다.\n"
        "- **집적**: 모인 물은 가라앉고, 뜨는 플라스틱은 남아 쌓입니다."
    )
with right:
    st.subheader("AI 모델 비교(Orange3, 5겹 교차검증)")
    st.dataframe(pd.read_csv(model.ROOT / "data/model_scores.csv").round(3), hide_index=True, width="stretch")
    st.caption("학습에 없던 바람 조건에서는 R² 0.96, 통째로 뺀 해역에서는 R² 0.87이었습니다.")

with st.expander("데이터 출처와 한계"):
    st.markdown((model.ROOT / "data/SOURCES.md").read_text(encoding="utf-8"))
