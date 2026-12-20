import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="StayGuard AI",
    page_icon="🏨",
    layout="wide"
)

# 비밀번호 인증
try:
    password = st.secrets.get("APP_PASSWORD", "")
except Exception:
    password = ""

if not password:
    st.warning("Streamlit Secrets에 APP_PASSWORD를 설정해 주세요.")
    st.stop()

if not st.session_state.get("authenticated", False):
    st.title("🏨 StayGuard AI")
    entered = st.text_input("비밀번호", type="password")

    if st.button("로그인"):
        if entered == password:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("비밀번호를 확인해 주세요.")
    st.stop()

BASE = Path(__file__).parent

@st.cache_resource
def load_model():
    return joblib.load(BASE / "stayguard_model.joblib")

model = load_model()
exchange_rate = st.sidebar.number_input(
    "환율 (1 EUR당 원)",
    min_value=1.0,
    value=1600.0,
    step=10.0
)
demo = pd.read_csv(BASE / "demo_bookings.csv")

st.title("🏨 StayGuard AI")
st.caption("호텔 예약 취소 위험 및 관리 우선순위 지원")

tab1, tab2, tab3, tab4 = st.tabs([
    "예약 대시보드",
    "AI 취소 예측",
    "관리 우선순위",
    "모델 검증"
])

with tab1:
    st.subheader("예약 현황")
    col1, col2, col3 = st.columns(3)
    col1.metric("시연 예약 수", f"{len(demo):,}")
    col2.metric("실제 취소율",
                f"{demo['actual_cancel'].mean():.1%}")
    col3.metric("평균 예측 위험",
                f"{demo['cancel_probability'].mean():.1%}")

    summary = demo.groupby("hotel")["actual_cancel"].mean()
    st.bar_chart(summary)

with tab2:
    st.subheader("개별 예약 취소 위험 예측")

    row = demo.iloc[0:1][list(model.feature_names_in_)].copy()

    with st.form("prediction"):
        row["hotel"] = st.selectbox(
            "호텔 유형", ["City Hotel", "Resort Hotel"]
        )

        row["lead_time"] = st.number_input(
            "리드타임", min_value=0, value=30
        )

        row["stays_in_week_nights"] = st.number_input(
            "평일 숙박 일수", min_value=0, value=3
        )

        row["stays_in_weekend_nights"] = st.number_input(
            "주말 숙박 일수", min_value=0, value=1
        )

        row["adults"] = st.number_input(
            "성인 수", min_value=1, value=2
        )

                market_labels = {
            "Online TA": "온라인 여행사",
            "Offline TA/TO": "오프라인 여행사·여행업체",
            "Direct": "직접 예약",
            "Groups": "단체 예약",
            "Corporate": "기업 예약",
            "Aviation": "항공사 연계 예약",
            "Complementary": "무료 제공 예약",
            "Undefined": "미분류"
        }

        row["market_segment"] = st.selectbox(
            "예약 시장",
            options=list(market_labels.keys()),
            format_func=lambda x: market_labels[x]
        )

        row["is_repeated_guest"] = st.selectbox(
            "재방문 여부", [0, 1]
        )

        quote = st.number_input(
            "예약 견적 총액 (원)",
            min_value=0,
            value=640000,
            step=10000
        )

        submitted = st.form_submit_button("위험도 예측")

    if submitted:
        nights = (
            row["stays_in_week_nights"].iloc[0]
            + row["stays_in_weekend_nights"].iloc[0]
        )

        if nights == 0:
            st.error("숙박 일수를 1일 이상 입력해 주세요.")
        else:
            prob = model.predict_proba(row)[0, 1]

            st.metric("모델 추정 취소 확률", f"{prob:.1%}")
            st.progress(float(prob))

            st.metric(
                "위험노출금액",
                f"{prob * quote:,.0f}원"
            )

            st.caption(
                "확률 추정치와 견적 금액을 활용한 참고값입니다."
            )
with tab3:
    st.subheader("예약 관리 우선순위")

    limit = st.slider("표시할 예약 수", 5, 50, 10)

    ranked = demo.copy()

    ranked["risk_value"] = (
        ranked["cancel_probability"] * ranked["booking_value"]
    )

    ranked = ranked.sort_values("risk_value", ascending=False)

    display_df = ranked[
        ["hotel", "lead_time", "cancel_probability",
         "booking_value", "risk_value"]
    ].head(limit).copy()

    display_df["booking_value"] *= exchange_rate
    display_df["risk_value"] *= exchange_rate
    display_df["cancel_probability"] *= 100

    display_df = display_df.rename(columns={
        "hotel": "호텔 유형",
        "lead_time": "리드타임",
        "cancel_probability": "취소 확률(%)",
        "booking_value": "예약 금액(원)",
        "risk_value": "위험노출금액(원)"
    })

    st.dataframe(display_df.round(1), use_container_width=True)
    st.caption("위험노출금액은 실제 손실액을 의미하지 않습니다.")
with tab4:
    st.subheader("검증 데이터 모델 비교")
    st.dataframe(
        pd.read_csv(BASE / "model_comparison.csv", index_col=0)
    )

    st.subheader("최종 테스트 결과")
    st.dataframe(
        pd.read_csv(BASE / "test_result.csv", index_col=0)
    )
