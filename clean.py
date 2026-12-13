"""raw/따릉이_C.csv를 읽어 결함을 고치고 data/clean.csv로 저장한다.

실행: python clean.py
README 2절의 줄 수는 이 스크립트가 화면에 찍는 숫자를 그대로 옮긴 것이다.
결측(기온 -99, 강수량 빈칸)은 여기서 채우지 않는다. 훈련·테스트를 나누기 전에
통계를 내면 테스트 정보가 새므로, train.py의 make_pipeline이 훈련 데이터로만 채운다.
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
RAW = BASE / "raw" / "따릉이_C.csv"
OUT = BASE / "data" / "clean.csv"

DAYS = ["월", "화", "수", "목", "금", "토", "일"]
EN = {"Mon": "월", "Tue": "화", "Wed": "수", "Thu": "목", "Fri": "금", "Sat": "토", "Sun": "일"}


def to_short_day(s: str) -> str:
    """'토', 'Sat', '토요일' → '토'."""
    s = str(s).strip()
    if s in EN:
        return EN[s]
    return s[0] if s[0] in DAYS else s


def main() -> None:
    df = pd.read_csv(RAW, encoding="utf-8-sig")
    print(f"원본: {len(df)}줄, {df.shape[1]}열")

    # 1. 요일 표기 통일 (실제 날짜의 요일과 맞는지도 확인)
    before = df["요일"].copy()
    df["요일"] = df["요일"].map(to_short_day)
    n_day = int((before != df["요일"]).sum())
    real = pd.to_datetime(df["날짜"]).dt.dayofweek.map(lambda i: DAYS[i])
    mismatch = int((real != df["요일"]).sum())
    assert set(df["요일"]) <= set(DAYS), "알 수 없는 요일 표기가 남았다"
    print(f"[1] 요일 표기 통일: {n_day}줄 변경 (날짜로 계산한 요일과 불일치 {mismatch}줄)")

    # 2. 기온 문자열: '14.7도' → 14.7
    is_str = df["기온"].astype(str).str.endswith("도")
    n_str = int(is_str.sum())
    df["기온"] = pd.to_numeric(df["기온"].astype(str).str.replace("도", "", regex=False))
    print(f"[2] 기온 '도' 제거 후 숫자 변환: {n_str}줄")

    # 3. 기온 -99 센티널 → 결측
    is_99 = df["기온"] == -99
    n_99 = int(is_99.sum())
    df.loc[is_99, "기온"] = np.nan
    print(f"[3] 기온 -99 → 결측: {n_99}줄 (train.py에서 훈련 데이터 중앙값으로 채움)")

    # 4. 거치대수 음수 → 같은 대여소의 양수 값으로 복구
    neg = df["거치대수"] < 0
    n_neg = int(neg.sum())
    good = df.loc[~neg].groupby("대여소번호")["거치대수"].agg(["nunique", "first"])
    assert (good["nunique"] == 1).all(), "같은 대여소인데 거치대수가 다른 곳이 있다"
    fixed = 0
    for idx in df.index[neg]:
        stn = df.at[idx, "대여소번호"]
        assert stn in good.index, f"대여소 {stn}은 양수 값이 없어 복구할 수 없다"
        ref = int(good.at[stn, "first"])
        assert abs(df.at[idx, "거치대수"]) == ref, f"대여소 {stn}: 부호만 다른 값이 아니다"
        df.at[idx, "거치대수"] = ref
        fixed += 1
    print(f"[4] 거치대수 음수 → 같은 대여소의 양수 값으로 복구: {fixed}/{n_neg}줄")

    # 5. 강수량 결측: 채우지 않고 줄 수만 센다
    n_rain = int(df["강수량"].isna().sum())
    print(f"[5] 강수량 결측: {n_rain}줄 (train.py에서 훈련 데이터 중앙값으로 채움)")

    # 6. 완전 중복행 삭제 (고치기 전 원본 기준 17줄이 README 기준과 같다)
    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[6] 완전 중복행 삭제: {n_dup}줄 → {len(df)}줄")

    # 7. 개인정보 열 삭제
    # 8. 누출 열 삭제
    df = df.drop(columns=["담당자연락처", "대여건수"])
    print("[7] 담당자연락처 열 삭제 (개인정보)")
    print("[8] 대여건수 열 삭제 (정답 누출)")

    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8")
    print(f"저장: {OUT.relative_to(BASE)} ({len(df)}줄, 열: {list(df.columns)})")
    print("남은 결측:", df.isna().sum()[df.isna().sum() > 0].to_dict())


if __name__ == "__main__":
    main()
