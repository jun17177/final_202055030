"""Streamlit 따릉이 대여 예측 화면.

실행: streamlit run app.py   (먼저 python clean.py)
대여소의 하루 조건을 넣으면 그날 대여가 「많음」인지 「적음」인지 보여 준다.
"""
import pandas as pd
import streamlit as st

from train import APP_MODEL, FEATURES, fit_app_model

DAYS = ["월", "화", "수", "목", "금", "토", "일"]
TYPES = ["역세권", "주거지", "공원", "대학가"]

# 한계 안내문: README 6절과 같은 문장을 쓴다
LIMITS = [
    "이 모델은 서울시 실제 기록이 아니라 규칙으로 만든 가상 데이터 600줄로 학습했다. "
    "실제 따릉이 대여량을 예측하는 데 쓸 수 없다.",
    "「많음/적음」 두 단계만 맞히며 몇 건 빌려 가는지는 알 수 없다. "
    "테스트 정확도는 약 85%라 열 번 중 한 두 번은 틀린다.",
    "대학가는 대여소 한 곳(15줄)뿐이라 대학가 예측은 믿기 어렵다. "
    "공휴일·행사·미세먼지 같은 조건은 입력에 없어서 반영하지 못한다.",
]


@st.cache_resource
def load():
    model, train = fit_app_model()
    return model, train[["거치대수", "기온", "강수량", "풍속"]].agg(["min", "max"])


def check_values(stations, temp, rain, wind, kind):
    """(거절 사유 목록, 경고 목록)을 돌려준다."""
    errors, warns = [], []
    if stations <= 0:
        errors.append("거치대수는 1 이상이어야 한다. 0 이하의 거치대는 있을 수 없다.")
    if not -20 <= temp <= 45:
        errors.append("기온은 -20~45도 사이여야 한다. 이 범위를 벗어나는 날씨는 입력 오류로 본다.")
    if rain < 0:
        errors.append("강수량은 0 이상이어야 한다.")
    if wind < 0:
        errors.append("풍속은 0 이상이어야 한다.")
    if errors:
        return errors, warns
    rng = load()[1]
    for name, v, unit in [("거치대수", stations, "개"), ("기온", temp, "도"),
                          ("강수량", rain, "mm"), ("풍속", wind, "m/s")]:
        lo, hi = rng.loc["min", name], rng.loc["max", name]
        if not lo <= v <= hi:
            warns.append(f"{name} 입력값({v:g}{unit})이 학습한 범위({lo:g}~{hi:g}{unit}) 밖이라 예측을 믿기 어렵다.")
    if kind == "대학가":
        warns.append("대학가는 학습 데이터에 대여소 한 곳(15줄)뿐이라 예측을 믿기 어렵다.")
    return errors, warns


st.set_page_config(page_title="따릉이 대여 예측", page_icon="🚲")
st.title("🚲 따릉이 대여 예측")
st.write("대여소의 하루 조건을 넣으면 그날 대여가 **많음**인지 **적음**인지 알려 준다.")

c1, c2 = st.columns(2)
with c1:
    day = st.selectbox("요일", DAYS, index=5)
    kind = st.selectbox("대여소 유형", TYPES)
    stations = st.number_input("거치대수(개)", value=20, step=1)
with c2:
    temp = st.number_input("기온(도)", value=22.0, step=0.5)
    rain = st.number_input("강수량(mm)", value=0.0, step=0.5)
    wind = st.number_input("풍속(m/s)", value=2.5, step=0.1)

if st.button("예측하기", type="primary"):
    errors, warns = check_values(stations, temp, rain, wind, kind)
    if errors:
        for e in errors:
            st.error(e)
        st.info("입력을 고친 뒤 다시 눌러 주세요. 잘못된 값으로는 예측하지 않는다.")
    else:
        model = load()[0]
        row = pd.DataFrame([{"요일": day, "대여소유형": kind, "거치대수": stations,
                             "기온": temp, "강수량": rain, "풍속": wind}])[FEATURES]
        pred = model.predict(row)[0]
        p_many = model.predict_proba(row)[0][list(model.classes_).index("많음")]
        st.subheader(f"예측: 대여 {pred}")
        st.metric("「많음」일 확률", f"{p_many:.0%}")
        for w in warns:
            st.warning(w)
        st.caption(f"입력: {day}요일 · {kind} · 거치대 {stations}개 · {temp}도 · 강수 {rain}mm · 풍속 {wind}m/s"
                   f" (모델: {APP_MODEL})")

st.divider()
st.markdown("**⚠️ 한계 안내**")
for t in LIMITS:
    st.markdown(f"- {t}")
