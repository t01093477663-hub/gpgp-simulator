# 북태평양 플라스틱 집적 시뮬레이터

동아시아에서 유출된 플라스틱이 태평양 거대 쓰레기 지대(GPGP)에 모이는 과정을, 관측된 해류와 바람, Orange3로 고른 AI 모델로 예측하는 지구과학-AI 융합 프로젝트입니다.

**웹에서 바로 보기: https://t01093477663-hub.github.io/gpgp-simulator/**

![QR코드](qr_code.png)

## 파일

| 파일 | 내용 |
|---|---|
| `gpgp_ocean_data.csv` | 학습 데이터(2° 격자 1,792칸 × 바람 조건 11가지 = 19,712행) |
| `gpgp_prediction_model.ows` | Orange3 워크플로 |
| `gpgp_predicted_result.csv` | Orange3 Predictions에서 저장한 세 모델의 예측값 |
| `app.py`, `model.py`, `requirements.txt` | Streamlit 웹 앱 |
| `index.html`, `web-data.js` | 스마트폰에서도 바로 열리는 웹 페이지 |
| `data/` | 워크플로 캡처, 모델 점수, 관측 비교, 출처와 한계 |
| `pipeline/` | 데이터 수집부터 웹 데이터 생성까지의 코드(단계 순서대로 번호) |

## 방법

1. **데이터**: 표류부이 관측으로 1° 평균 해류를, ERA5 바람으로 에크만 유속을 구했습니다. 바람 가중치 0~2의 11가지 조건에서 입자 2만 개씩을 15년 동안 추적해 집적 밀도를 얻었습니다. 수렴 지수는 에크만 유속의 수렴에 바람 가중치를 곱한 값(1/년)입니다.
2. **AI 학습**: 입력은 위도, 경도, 해류 유속, 풍속, 바람 가중치, 수렴 지수이고 타겟은 `log10(집적 밀도 + 0.1)`입니다. Orange3 매개변수: Random Forest 트리 100개, 5개 미만 분할 중지, 난수 고정. Linear Regression과 Tree는 기본값.
3. **결과 추출과 웹**: 가장 정확한 Random Forest의 예측을 웹 앱에 연결했습니다.

| 모델(5겹 교차검증) | RMSE | R² |
|---|---|---|
| Random Forest | 0.070 | 0.993 |
| Tree | 0.098 | 0.987 |
| Linear Regression | 0.605 | 0.497 |

교차검증은 비슷한 바람 조건이 학습과 평가에 섞여 점수가 후하게 나옵니다. 처음 보는 바람 조건에서는 R² 0.96, 통째로 뺀 해역에서는 0.87이었습니다(`pipeline/3_strict_validation.py`). NOAA 관측 농도와 시뮬레이션 밀도의 순위상관계수는 0.55(격자 496칸)입니다.

![Orange3 워크플로](data/orange_workflow.png)

## 내 컴퓨터에서 실행

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

Orange3에서 `.ows`를 열려면 Options > Add-ons에서 **Geo**를 설치하고, CSV와 같은 폴더에 두세요.

데이터를 처음부터 다시 만들려면 `pipeline/`의 1a, 1b, `field.py`, 1c, 1d를 한 작업 폴더에서 차례로 실행합니다. 1d에는 NOAA 자료 `microplastics.csv`가, 4번에는 Natural Earth `ne_50m_land.geojson`이 필요합니다.

## 출처와 한계

[data/SOURCES.md](data/SOURCES.md)를 보세요. AI는 관측값이 아니라 시뮬레이션 결과를 학습했고, 총 중량은 Lebreton 외(2018)의 7.9만 톤에 배율을 맞춘 값입니다.
