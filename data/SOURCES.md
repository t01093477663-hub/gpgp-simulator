**출처**

- 해류: NOAA Global Drifter Program 6시간 자료(AWS 공개 데이터)
- 바람: ECMWF ERA5 10 m 바람, 2002~2021년 매월 2회(2일씩) 표본 평균(Google Cloud 공개 데이터)
- 관측: NOAA NCEI Marine Microplastics Database, [doi:10.25921/v8gj-k896](https://doi.org/10.25921/v8gj-k896). 2026년 10월 스냅숏을 [mere0125/microplastics-atlas](https://github.com/mere0125/microplastics-atlas)에서 받음
- GPGP 현황: Lebreton et al. (2018), *Scientific Reports*. 160만 km², 7.9만 톤, 미세플라스틱 무게 비율 8%
- 유출량: Jambeck et al. (2015), *Science*. 중국, 필리핀 범위의 중앙값

**한계**

- 실시간 관측이 아니라 평균 해류로 계산한 시뮬레이션입니다. AI는 관측값이 아니라 이 시뮬레이션 결과를 학습했습니다.
- 총 중량은 기준 조건에서 7.9만 톤이 되도록 배율을 맞췄습니다.
- 미세플라스틱 비율은 기준 조건을 8%로 두고, 떠 있은 시간이 길수록 늘어난다고 가정했습니다.
- 중국 안의 출발지 배분과 한국·일본 유출량(합 6만 톤)은 가정값입니다. 해상에서 버려진 어구는 포함하지 않았습니다.
