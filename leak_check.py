"""대여건수가 정답을 새게 하는 열인지 확인하는 실험(README 2절 8번의 근거).

실행: python leak_check.py   (raw/따릉이_C.csv 필요)
깊이 3 결정트리로 대여건수를 넣었을 때와 뺐을 때의 테스트 정확도를 비교한다.
"""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from clean import to_short_day

RAW = Path(__file__).resolve().parent / "raw" / "따릉이_C.csv"

df = pd.read_csv(RAW, encoding="utf-8-sig").drop_duplicates()
df["기온"] = pd.to_numeric(df["기온"].astype(str).str.replace("도", "", regex=False))
df.loc[df["기온"] == -99, "기온"] = float("nan")
df["거치대수"] = df["거치대수"].abs()
df["요일"] = df["요일"].map(to_short_day)
train, test = train_test_split(df, test_size=0.2, stratify=df["대여수준"], random_state=42)


def score(cols_num, cols_cat):
    pre = ColumnTransformer(
        [("n", SimpleImputer(strategy="median"), cols_num),
         ("c", OneHotEncoder(handle_unknown="ignore"), cols_cat)]
    )
    m = make_pipeline(pre, DecisionTreeClassifier(max_depth=3, random_state=42))
    m.fit(train[cols_num + cols_cat], train["대여수준"])
    return m.score(test[cols_num + cols_cat], test["대여수준"])


base_num = ["거치대수", "기온", "강수량", "풍속"]
base_cat = ["요일", "대여소유형"]
print(f"대여건수 없이        : {score(base_num, base_cat):.3f}")
print(f"대여건수 포함        : {score(base_num + ['대여건수'], base_cat):.3f}")
print(f"대여건수 하나만      : {score(['대여건수'], []):.3f}")
print(f"기준선(항상 적음)    : {(test['대여수준'] == '적음').mean():.3f}")
