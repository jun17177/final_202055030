"""제출 전 점검 여덟 가지(표 14.2).

실행: python check.py            화면에만 출력
      python check.py 파일경로   같은 내용을 파일에도 저장
파일을 고치거나 지우지 않고, 파이썬 파일은 실행하지 않고 읽기만 한다.
"""
import ast
import re
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "raw"}
# 아직 채우지 않은 칸의 흔적
PLACEHOLDERS = ["작성 예정", "TODO", "TBD", "XXX", "____", "(AI에게 시킨 일마다", "[입력]", "[출력]"]
BAD_COLUMNS = ["이름", "성명", "학번", "연락처", "전화", "휴대폰", "주소", "이메일"]


def files(suffixes):
    for p in sorted(BASE.rglob("*")):
        if p.is_file() and p.suffix in suffixes and not (set(p.relative_to(BASE).parts) & SKIP_DIRS):
            yield p


def read(p: Path) -> str:
    return p.read_text(encoding="utf-8-sig", errors="replace")


def left_over(text: str) -> list[str]:
    return [m for m in PLACEHOLDERS if m in text]


def check_readme():
    p = BASE / "README.md"
    if not p.exists():
        return False, "README.md가 없다"
    t = read(p)
    if not re.search(r"[^\n]*넣으면[^\n]*", t):
        return False, "「넣으면」이 들어간 문제 문장이 없다"
    # 1절(문제)에 내용이 있는지: 「넣으면」이 1절 안에 있어야 한다
    sec1 = re.search(r"##\s*1\.[^\n]*\n(.*?)(?=\n##\s*2\.)", t, re.S)
    if not sec1 or "넣으면" not in sec1.group(1):
        return False, "1절(문제)에 「넣으면」 문장이 없다"
    bad = left_over(t)
    if bad:
        return False, f"빈칸 표시가 남아 있다: {bad}"
    empty = [h for h in re.findall(r"^##\s+(\d\..*)$", t, re.M)
             if not re.search(rf"^##\s+{re.escape(h)}\s*\n+\S", t, re.M)]
    if empty:
        return False, f"내용이 빈 절이 있다: {empty}"
    return True, "문제 문장이 있고 빈칸 표시가 없다"


def check_data():
    p = BASE / "data" / "clean.csv"
    if not p.exists():
        return False, "data/clean.csv가 없다"
    n = len(read(p).strip().splitlines()) - 1
    return (n >= 100, f"clean.csv {n}줄")


def check_syntax():
    bad = []
    for p in files({".py"}):
        try:
            ast.parse(read(p))
        except SyntaxError as e:
            bad.append(f"{p.name}:{e.lineno}")
    return (not bad, "문법 오류 " + ", ".join(bad) if bad else "모든 .py 문법 정상")


def check_evidence():
    log = BASE / "results" / "train_log.txt"
    srcs = [BASE / "train.py", BASE / "clean.py", BASE / "data" / "clean.csv"]
    if not log.exists():
        return False, "results/train_log.txt가 없다"
    older = [s.name for s in srcs if not s.exists() or s.stat().st_mtime > log.stat().st_mtime]
    if older:
        return False, f"train_log.txt가 더 오래됐다(다시 실행 필요): {older}"
    return True, "train_log.txt가 train.py·clean.py·clean.csv보다 나중에 만들어졌다"


def check_wrong():
    p = BASE / "results" / "wrong_examples.csv"
    return (p.exists(), "wrong_examples.csv 있음" if p.exists() else "results/wrong_examples.csv가 없다")


def check_secrets():
    pat = re.compile(r"""(api[_-]?key|secret|token|password)\s*[=:]\s*["'][^"'\s]{6,}["']""", re.I)
    pat2 = re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")
    hits = []
    for p in files({".py", ".md", ".txt", ".toml", ".env", ".yml", ".yaml"}):
        t = read(p)
        if pat.search(t) or pat2.search(t):
            hits.append(p.name)
    return (not hits, f"비밀키처럼 보이는 줄: {hits}" if hits else "비밀키 없음")


def check_privacy():
    p = BASE / "data" / "clean.csv"
    if not p.exists():
        return False, "data/clean.csv가 없다"
    df = pd.read_csv(p, dtype=str)
    cols = [c for c in df.columns if any(b in c for b in BAD_COLUMNS)]
    if cols:
        return False, f"개인정보 열 이름: {cols}"
    text = read(p)
    if re.search(r"01[016789][- ]?\d{3,4}[- ]?\d{4}", text) or re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text):
        return False, "휴대폰 번호 또는 이메일 형태의 값이 있다"
    return True, "개인정보 열·값 없음"


def check_ai_log():
    p = BASE / "AI_LOG.md"
    if not p.exists():
        return False, "AI_LOG.md가 없다"
    t = read(p)
    bad = left_over(t)
    if bad:
        return False, f"빈칸 표시가 남아 있다: {bad}"
    # 성찰 세 줄이 비어 있지 않은지
    for q in ["가장 크게 도와준 곳", "틀리거나 위험한 것", "다시 한다면"]:
        m = re.search(rf"{q}[^\n]*?[:：]\s*(\S.*)", t)
        if not m:
            return False, f"성찰 항목이 비어 있다: {q}"
    return True, "AI 기록과 성찰이 채워져 있다"


CHECKS = [
    ("1 README", check_readme),
    ("2 데이터", check_data),
    ("3 코드 문법", check_syntax),
    ("4 실행 증거", check_evidence),
    ("5 틀린 사례", check_wrong),
    ("6 비밀키", check_secrets),
    ("7 개인정보", check_privacy),
    ("8 AI 기록", check_ai_log),
]


def main() -> int:
    lines, fails = [], 0
    for name, fn in CHECKS:
        try:
            ok, msg = fn()
        except Exception as e:  # 점검 자체가 죽지 않게 한다
            ok, msg = False, f"점검 중 오류: {e}"
        fails += not ok
        lines.append(f"{'PASS' if ok else 'FAIL'}  {name}: {msg}")
    lines.append(f"FAIL {fails}개")
    text = "\n".join(lines)
    print(text)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text + "\n", encoding="utf-8")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
