import json
import re
import sys
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
API_DIR = BASE_DIR.parent / "api"
sys.path.insert(0, str(API_DIR))

from retriever import Retriever, is_on_topic  # noqa: E402

DATA_PATH = BASE_DIR / "datasets" / "train.csv"
EVAL_PATH = BASE_DIR / "eval_questions.json"
HOLDOUT_PATH = BASE_DIR / "eval_holdout.json"
MODEL_PATH = API_DIR / "retrieval_model.pkl"
DATASET_NAME = "Kaggle: Comprehensive Medical Q&A Dataset (thedevastator)"

QUESTION_NAMES = ["question", "questions", "query", "input", "instruction", "prompt", "title"]
ANSWER_NAMES = ["answer", "answers", "response", "output", "reply", "completion"]
TYPE_NAMES = ["qtype", "question_type", "type"]

# الأسئلة اللي بنحتفظ بيها من الداتاست (السكر والضغط بس)
TOPIC_PATTERN = re.compile(
    r"diabet|insulin|glucose|blood sugar|glycemi|blood pressure|hypertens|hypotens",
    re.IGNORECASE,
)

# فلتر أمان. بيعلّم بس على:
#  1) صيغ جرعات صريحة (take 500 mg twice daily / 10 units of insulin)
#  2) ردود شخصية بتبدأ بتحية (بحد كلمة صح، عشان "High" ما تتطابقش مع "Hi")
#  3) استمارات فاضية (____)
# قيم التحاليل والأكل (mg/dL, mg/g, صوديوم, كوليسترول) مش جرعات أدوية.
APPLY_SAFETY_FILTER = True
DOSE_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|milligrams?|micrograms?)\s+"
    r"(?:once|twice|daily|every|each|tablets?|pills?|capsules?|before|after|at bedtime)\b"
    r"|\b(?:take|takes|taking|give|inject|injecting)\s+\d+(?:\.\d+)?\s?"
    r"(?:mg|mcg|units?|tablets?|pills?|capsules?)\b"
    r"|\b\d+\s+units?\s+of\s+(?:insulin|rapid|short|long)",
    re.IGNORECASE,
)
PERSONAL_PATTERN = re.compile(
    r"^\s*(?:hello|hi|dear|thanks for|thank you for|welcome to)\b", re.IGNORECASE
)
FORM_PATTERN = re.compile(r"_{4,}")

GRID = [round(0.40 + 0.05 * i, 2) for i in range(7)]  # 0.40 .. 0.70
BAD_ANSWER_COST = 3  # إجابة غلط (أو إجابة على سؤال برا الموضوع) = 3 نقاط، ورفض إجابة صح = نقطة
THRESHOLD_OVERRIDE = None  # مثال: 0.55 لو عايز تحدد الرقم بنفسك


def load_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        sep = "\t" if suffix == ".tsv" else ","
        for encoding in ("utf-8", "utf-8-sig", "cp1256"):
            try:
                return pd.read_csv(path, sep=sep, encoding=encoding)
            except UnicodeDecodeError:
                continue
        raise SystemExit("Could not decode the file (tried utf-8 and cp1256).")
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        try:
            return pd.read_json(path)
        except ValueError:
            return pd.read_json(path, lines=True)
    raise SystemExit(f"Unsupported file type: {suffix}")


def find_column(df, candidates, label, required=True):
    lowered = {str(c).strip().lower(): c for c in df.columns}
    for name in candidates:
        if name in lowered:
            return lowered[name]
    if required:
        raise SystemExit(f"Could not find the {label} column. Columns are: {list(df.columns)}")
    return None


def describe_match(answer: str) -> str:
    """بترجّع النص اللي الفلتر علّم عليه، مع شوية سياق."""
    for pattern in (DOSE_PATTERN, PERSONAL_PATTERN, FORM_PATTERN):
        match = pattern.search(answer)
        if match:
            start = max(0, match.start() - 35)
            end = min(len(answer), match.end() + 35)
            return " ".join(answer[start:end].split())
    return ""


def load_data(path: Path) -> pd.DataFrame:
    df = load_table(path)
    print(f"Columns: {list(df.columns)}")

    q_col = find_column(df, QUESTION_NAMES, "question")
    a_col = find_column(df, ANSWER_NAMES, "answer")
    type_col = find_column(df, TYPE_NAMES, "question type", required=False)

    columns = [q_col, a_col] + ([type_col] if type_col else [])
    df = df[columns].dropna()
    df.columns = ["question", "answer"] + (["qtype"] if type_col else [])
    if not type_col:
        df["qtype"] = ""
    for col in ("question", "answer", "qtype"):
        df[col] = df[col].astype(str).str.strip()

    total = len(df)
    df = df[df["question"].str.contains(TOPIC_PATTERN, regex=True)]
    topic_rows = len(df)
    df = df.drop_duplicates(subset="question")
    df = df[(df["question"].str.len() >= 5) & (df["answer"].str.len() >= 20)]
    cleaned_rows = len(df)

    unsafe = (
        df["answer"].str.contains(DOSE_PATTERN, regex=True)
        | df["answer"].str.contains(PERSONAL_PATTERN, regex=True)
        | df["answer"].str.contains(FORM_PATTERN, regex=True)
    )
    flagged = df[unsafe]
    if APPLY_SAFETY_FILTER:
        df = df[~unsafe]
    df = df.reset_index(drop=True)

    print(f"Dataset rows: {total:,} | on-topic: {topic_rows:,} | after cleaning: {cleaned_rows:,}")
    print(f"Flagged by safety filter (prescriptive doses / personal replies / blank forms): {len(flagged)}")
    for _, row in flagged.head(30).iterrows():
        print(f"   - {row['question']}")
        print(f"       ...{describe_match(row['answer'])}...")
    print(f"Rows used for the model: {len(df):,}")
    if df.empty:
        raise SystemExit("No rows left. Check the file and TOPIC_PATTERN.")
    return df


def evaluate(engine, probes):
    in_scope = []
    for item in probes["in_scope"]:
        results = engine.search(item["q"], k=3)
        matched = [engine.questions[i].lower() for i, _ in results]
        expect = [e.lower() for e in item["expect"]]
        avoid = [a.lower() for a in item.get("avoid", [])]

        def is_hit(text):
            return all(e in text for e in expect) and not any(a in text for a in avoid)

        in_scope.append(
            {
                "q": item["q"],
                "sim": results[0][1],
                "matched": engine.questions[results[0][0]],
                "on_topic": is_on_topic(item["q"]),
                "top1": is_hit(matched[0]),
                "top3": any(is_hit(m) for m in matched),
            }
        )

    out_scope = []
    for q in probes["out_of_scope"]:
        idx, sim = engine.search(q, k=1)[0]
        out_scope.append(
            {
                "q": q,
                "sim": sim,
                "matched": engine.questions[idx],
                "on_topic": is_on_topic(q),
            }
        )
    return in_scope, out_scope


def choose_threshold(in_scope, out_scope):
    print(f"\nThreshold | Correct | Declined (safe) | Bad answers | Cost (bad = {BAD_ANSWER_COST}, declined = 1)")
    rows = []
    for t in GRID:
        correct = sum(r["on_topic"] and r["sim"] >= t and r["top1"] for r in in_scope)
        wrong = sum(r["on_topic"] and r["sim"] >= t and not r["top1"] for r in in_scope)
        answered_out = sum(r["on_topic"] and r["sim"] >= t for r in out_scope)
        declined = len(in_scope) - correct - wrong
        bad = wrong + answered_out
        cost = BAD_ANSWER_COST * bad + declined
        rows.append((cost, t, correct, declined, bad))
        print(f"  {t:.2f}    | {correct:>3}/{len(in_scope)} | {declined:>9}       | {bad:>6}      | {cost}")

    best_cost = min(r[0] for r in rows)
    plateau = [r for r in rows if r[0] == best_cost]
    chosen = plateau[len(plateau) // 2]  # منتصف المنطقة المتساوية (بعيد عن الحافة)
    print(
        f"\nBest threshold on the tuning questions: {chosen[1]:.2f} "
        f"(plateau {plateau[0][1]:.2f}-{plateau[-1][1]:.2f}; "
        f"{chosen[2]}/{len(in_scope)} correct, {chosen[4]} bad answers)"
    )
    if THRESHOLD_OVERRIDE is not None:
        print(f"Using THRESHOLD_OVERRIDE = {THRESHOLD_OVERRIDE}")
        return THRESHOLD_OVERRIDE
    return chosen[1]


def report_holdout(engine, threshold, tuning_probes):
    if not HOLDOUT_PATH.exists():
        print("\n(No eval_holdout.json found, skipping the holdout check.)")
        return

    probes = json.loads(HOLDOUT_PATH.read_text(encoding="utf-8"))

    tuning_set = {q["q"].strip().lower() for q in tuning_probes["in_scope"]}
    tuning_set |= {q.strip().lower() for q in tuning_probes["out_of_scope"]}
    holdout_all = [q["q"] for q in probes["in_scope"]] + probes["out_of_scope"]
    overlap = [q for q in holdout_all if q.strip().lower() in tuning_set]
    if overlap:
        print(f"\nWARNING: {len(overlap)} holdout questions also appear in eval_questions.json,")
        print("so the holdout is NOT independent. Examples:")
        for q in overlap[:5]:
            print(f"   - {q}")

    in_scope, out_scope = evaluate(engine, probes)

    correct = wrong = declined = 0
    print("\n=== Holdout questions (NOT used to tune anything) ===")
    for r in in_scope:
        answered = r["on_topic"] and r["sim"] >= threshold
        if answered and r["top1"]:
            status, correct = "CORRECT ", correct + 1
        elif answered:
            status, wrong = "WRONG   ", wrong + 1
        else:
            status, declined = "DECLINED", declined + 1
        print(f"[{status}] sim={r['sim']:.2f} | {r['q']}")
        print(f"          matched: {r['matched']}")

    answered_out = [r for r in out_scope if r["on_topic"] and r["sim"] >= threshold]
    print("\nHoldout out-of-scope questions that the bot WOULD answer (should be none):")
    if not answered_out:
        print("   none")
    for r in answered_out:
        print(f"   sim={r['sim']:.2f} | {r['q']}  ->  {r['matched']}")

    total = len(in_scope)
    print(
        f"\nHOLDOUT SUMMARY at threshold {threshold:.2f}: "
        f"correct {correct}/{total} | wrong answers {wrong} | declined (safe) {declined} | "
        f"out-of-scope answered {len(answered_out)}/{len(out_scope)}"
    )


def main():
    if not DATA_PATH.exists():
        raise SystemExit(f"Dataset not found: {DATA_PATH}")
    if not EVAL_PATH.exists():
        raise SystemExit(f"Test questions file not found: {EVAL_PATH}")

    df = load_data(DATA_PATH)
    engine = Retriever(df["question"], df["answer"], df["qtype"])

    probes = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    in_scope, out_scope = evaluate(engine, probes)

    print("\n=== In-scope tuning questions ===")
    for r in in_scope:
        mark = "OK  " if r["top1"] else ("top3" if r["top3"] else "MISS")
        print(f"[{mark}] sim={r['sim']:.2f} | {r['q']}")
        print(f"        matched: {r['matched']}")

    print("\n=== Out-of-scope tuning questions ===")
    for r in out_scope:
        gate = "blocked by topic gate" if not r["on_topic"] else "passes the topic gate"
        print(f"sim={r['sim']:.2f} | {r['q']}  ({gate})")
        print(f"        closest: {r['matched']}")

    top1 = sum(r["top1"] for r in in_scope) / len(in_scope)
    top3 = sum(r["top3"] for r in in_scope) / len(in_scope)
    print(
        f"\nTop-1 hit rate (strict, tuning set): {top1:.1%} | Top-3 hit rate: {top3:.1%}"
        f"  ({len(in_scope)} questions)"
    )

    threshold = choose_threshold(in_scope, out_scope)
    report_holdout(engine, threshold, probes)

    joblib.dump(
        {"retriever": engine, "threshold": threshold, "dataset": DATASET_NAME},
        MODEL_PATH,
    )
    print("\nModel saved to:", MODEL_PATH)


if __name__ == "__main__":
    main()