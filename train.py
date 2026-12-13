"""기준선과 모델 여러 개를 비교하고 results/에 저장한다.

실행: python train.py   (먼저 python clean.py)
만드는 것: results/train_log.txt (화면에 낸 내용 전부), results/wrong_examples.csv
app.py도 이 파일의 fit_app_model()을 불러 같은 방식으로 모델을 만든다.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "clean.csv"
RESULTS = BASE / "results"

SEED = 42
CAT = ["요일", "대여소유형"]
NUM = ["거치대수", "기온", "강수량", "풍속"]
FEATURES = CAT + NUM
TARGET = "대여수준"
LABELS = ["적음", "많음"]  # 혼동행렬의 행·열 순서
APP_MODEL = "결정트리(깊이 3)"  # 앱에 넣을 모델 이름 (아래 표의 교차검증 결과를 보고 정함)


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA)


def preprocess() -> ColumnTransformer:
    """전처리. 결측은 훈련 데이터의 중앙값으로 채운다(fit은 훈련 데이터에만 일어난다)."""
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer([("num", num, NUM), ("cat", cat, CAT)])


def build_models() -> dict:
    def pipe(model):
        return make_pipeline(preprocess(), model)

    return {
        "기준선(항상 적음)": pipe(DummyClassifier(strategy="most_frequent")),
        "로지스틱회귀": pipe(LogisticRegression(max_iter=1000, random_state=SEED)),
        "결정트리(깊이 3)": pipe(DecisionTreeClassifier(max_depth=3, random_state=SEED)),
        "결정트리(깊이 제한 없음)": pipe(DecisionTreeClassifier(random_state=SEED)),
        "신경망(은닉층 16-8)": pipe(
            MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=SEED)
        ),
    }


def split(df: pd.DataFrame):
    """훈련·테스트를 먼저 나눈다(80:20, 정답 비율 유지, 시드 고정)."""
    return train_test_split(
        df, test_size=0.2, stratify=df[TARGET], random_state=SEED
    )


def fit_app_model():
    """앱에 넣을 모델을 훈련 데이터로만 학습해 (모델, 훈련 데이터)를 돌려준다."""
    train, _ = split(load_data())
    model = build_models()[APP_MODEL]
    model.fit(train[FEATURES], train[TARGET])
    return model, train


def tree_rules(model) -> str:
    """결정트리 규칙을 원래 단위로 풀어 쓴다(표준화 되돌림)."""
    pre, clf = model[0], model[-1]
    scaler = pre.named_transformers_["num"][-1]
    names = list(pre.get_feature_names_out())
    t = clf.tree_
    out_lines: list[str] = []

    def walk(node: int, depth: int) -> None:
        pad = "  " * depth
        if t.feature[node] < 0:
            cls = clf.classes_[int(np.argmax(t.value[node]))]
            out_lines.append(f"{pad}→ {cls} (표본 {int(t.n_node_samples[node])}줄)")
            return
        name = names[t.feature[node]]
        thr = t.threshold[node]
        if name.startswith("num__"):
            i = NUM.index(name[5:])
            thr = thr * scaler.scale_[i] + scaler.mean_[i]
            label = name[5:]
        else:
            label = name[5:]
        out_lines.append(f"{pad}{label} <= {thr:.2f} 이면")
        walk(t.children_left[node], depth + 1)
        out_lines.append(f"{pad}{label} > {thr:.2f} 이면")
        walk(t.children_right[node], depth + 1)

    walk(0, 0)
    return "\n".join(out_lines)


def main() -> None:
    lines: list[str] = []

    def out(text: str = "") -> None:
        print(text)
        lines.append(text)

    df = load_data()
    train, test = split(df)
    out(f"데이터: {len(df)}줄 → 훈련 {len(train)}줄, 테스트 {len(test)}줄 (random_state={SEED})")
    out(f"입력 열: {FEATURES}")
    out(f"정답 비율(전체): {df[TARGET].value_counts(normalize=True).round(3).to_dict()}")
    out(f"결측(훈련 데이터): {train[FEATURES].isna().sum()[lambda s: s > 0].to_dict()}")
    out()

    # 모델 비교 표: 교차검증은 훈련 데이터 안에서만 한다(테스트 데이터는 마지막에 한 번)
    rows, fitted = [], {}
    for name, model in build_models().items():
        cv = cross_val_score(model, train[FEATURES], train[TARGET], cv=5)
        model.fit(train[FEATURES], train[TARGET])
        tr = accuracy_score(train[TARGET], model.predict(train[FEATURES]))
        te = accuracy_score(test[TARGET], model.predict(test[FEATURES]))
        rows.append((name, tr, cv.mean(), te, tr - te))
        fitted[name] = model

    out(f"{'모델':<22}{'훈련':>8}{'교차검증':>10}{'테스트':>8}{'훈련-테스트':>12}")
    for name, tr, cv, te, gap in rows:
        out(f"{name:<22}{tr:>8.3f}{cv:>10.3f}{te:>8.3f}{gap:>12.3f}")
    out()

    # 앱에 넣을 모델: 기준선을 뺀 모델 중 교차검증 정확도가 가장 높은 것과 비교해 확인
    best_cv = max(rows[1:], key=lambda r: r[2])[0]
    out(f"교차검증 정확도가 가장 높은 모델: {best_cv}")
    out(f"앱에 넣은 모델: {APP_MODEL}")
    out()

    model = fitted[APP_MODEL]
    pred = model.predict(test[FEATURES])
    cm = confusion_matrix(test[TARGET], pred, labels=LABELS)
    out(f"혼동행렬 — {APP_MODEL} (테스트 {len(test)}줄, 행=실제, 열=예측)")
    out(f"{'':>10}{'예측 적음':>10}{'예측 많음':>10}")
    for i, lab in enumerate(LABELS):
        out(f"{'실제 ' + lab:>10}{cm[i, 0]:>10}{cm[i, 1]:>10}")
    tn, fp, fn, tp = cm.ravel()
    out(f"많음을 적음으로 잘못 예측: {fn}건 / 적음을 많음으로 잘못 예측: {fp}건")
    out()

    # 틀린 사례 저장
    proba = model.predict_proba(test[FEATURES])[:, list(model.classes_).index("많음")]
    wrong = test.assign(예측=pred, 많음확률=proba.round(3))
    wrong = wrong[wrong[TARGET] != wrong["예측"]].sort_values("많음확률")
    RESULTS.mkdir(exist_ok=True)
    wrong.to_csv(RESULTS / "wrong_examples.csv", index=False, encoding="utf-8")
    out(f"틀린 사례 {len(wrong)}건 저장: results/wrong_examples.csv")
    out(wrong.head(10).to_string(index=False))

    # 결정트리 규칙: 표준화를 되돌려 원래 단위(도, mm, m/s)로 보여 준다
    if APP_MODEL.startswith("결정트리"):
        out()
        out("결정트리 규칙 (원래 단위)")
        out(tree_rules(model))

    (RESULTS / "train_log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
