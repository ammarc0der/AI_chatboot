import json
import sys
from collections import Counter
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
API_DIR = BASE_DIR.parent / "api"
sys.path.insert(0, str(API_DIR))

from text_utils import normalize  # noqa: E402

INTENTS_PATH = BASE_DIR / "intents.json"
MODEL_PATH = API_DIR / "model.pkl"

# لو ثقة الموديل أقل من الرقم ده، الـ API بيرد "مش متأكد"
# (رقم أعلى = أكتر حذر، مناسب للمحتوى الصحي)
THRESHOLD = 0.45


def load_intents():
    data = json.loads(INTENTS_PATH.read_text(encoding="utf-8"))
    texts, labels, responses = [], [], {}
    for intent in data["intents"]:
        tag = intent["tag"]
        replies = intent["responses"]
        for lang in ("ar", "en"):
            if not replies.get(lang):
                raise SystemExit(f"Intent '{tag}' is missing '{lang}' responses.")
        responses[tag] = {"ar": replies["ar"], "en": replies["en"]}
        for pattern in intent["patterns"]:
            texts.append(normalize(pattern))
            labels.append(tag)
    return texts, labels, responses


def build_pipeline():
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
            ),
            ("clf", LogisticRegression(max_iter=2000, C=10)),
        ]
    )


def main():
    texts, labels, responses = load_intents()
    counts = Counter(labels)

    print(f"Intents: {len(counts)} | Patterns: {len(texts)}")
    for tag, n in sorted(counts.items()):
        print(f"  {tag}: {n}")

    min_count = min(counts.values())
    if min_count < 3:
        raise SystemExit("Each intent needs at least 3 example patterns (10+ is better).")

    # Cross-validation: بيقيس الدقة على أسئلة الموديل ماشافهاش وقت التدريب
    folds = min(5, min_count)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    predicted = cross_val_predict(build_pipeline(), texts, labels, cv=cv)

    print(f"\nCross-validated accuracy ({folds}-fold): {accuracy_score(labels, predicted):.3f}")
    print(classification_report(labels, predicted, zero_division=0))

    pipeline = build_pipeline().fit(texts, labels)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": pipeline, "responses": responses, "threshold": THRESHOLD},
        MODEL_PATH,
    )
    print("Model saved to:", MODEL_PATH)


if __name__ == "__main__":
    main()