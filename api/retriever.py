import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from text_utils import normalize

# كلمات القوالب اللي بتتكرر في كل سؤال، بنشيلها عشان التركيز يبقى على الموضوع
STOP_WORDS = {
    "what", "whats", "are", "is", "am", "was", "were", "be", "been", "being",
    "the", "a", "an", "of", "for", "to", "in", "on", "at", "by", "with", "and", "or",
    "how", "do", "does", "did", "can", "could", "should", "would", "will",
    "i", "me", "my", "we", "you", "your", "it", "its", "this", "that", "there",
    "about", "tell", "explain", "please", "know", "want", "need", "get", "some", "any", "if",
}

# أنواع الأسئلة: بنوحّد الصيغ المختلفة (treated/treatment/cure...) في كلمة واحدة
TYPE_TOKENS = {
    "symptoms", "causes", "treatment", "diagnosis",
    "prevention", "risk", "complications", "definition",
}
_TYPE_WORDS = {
    "symptoms": ["symptom", "symptoms", "sign", "signs"],
    "causes": ["cause", "causes", "caused", "why"],
    "treatment": [
        "treat", "treated", "treating", "treatment", "treatments",
        "therapy", "cure", "manage", "management", "medication", "medications", "medicine",
    ],
    "diagnosis": [
        "diagnose", "diagnosed", "diagnosis", "diagnosing",
        "test", "tests", "testing", "screening", "detect", "check", "checked",
    ],
    "prevention": ["prevent", "preventing", "prevention", "avoid", "avoiding"],
    "risk": ["risk", "risks", "susceptible", "likely"],
    "complications": ["complication", "complications", "outlook", "prognosis"],
}
WORD_MAP = {word: [token] for token, words in _TYPE_WORDS.items() for word in words}
WORD_MAP["lower"] = ["prevention", "treatment"]
WORD_MAP["reduce"] = ["prevention", "treatment"]
WORD_MAP["bp"] = ["blood", "pressure"]

# مرادفات بتتطبق على أسئلة الداتا وعلى كلام المستخدم
PHRASES = [
    (re.compile(r"\blow blood (?:sugar|glucose)\b"), "hypoglycemia"),
    (re.compile(r"\bhigh blood (?:sugar|glucose)\b"), "hyperglycemia"),
]
# مرادفات على كلام المستخدم بس (عشان ما نلخبطش أسئلة زي pulmonary hypertension)
QUERY_PHRASES = [
    (re.compile(r"(?<!pulmonary )(?<!portal )(?<!ocular )\bhypertension\b"), "high blood pressure"),
    (re.compile(r"(?<!orthostatic )\bhypotension\b"), "low blood pressure"),
]

# لو سؤال النوع مختلف، التشابه بيتضرب في الرقم ده
TYPE_MISMATCH_PENALTY = 0.6
# أفضلية صغيرة جداً لأسئلة "What is" لما السؤال تعريف (بتحسم التعادل بس)
DEFINITION_TIE_BREAK = 0.001

# حارس التضارب: low مقابل high، و type 1 مقابل type 2.
# drop/fall = القيمة نزلت، rise/spike = القيمة طلعت. (مش بنضيف decrease/increase لأن
# "how to decrease my blood pressure" معناها الضغط العالي)
LOW_WORDS = {"low", "hypoglycemia", "hypotension", "drop", "dropping", "fall", "falling"}
HIGH_WORDS = {"high", "hyperglycemia", "hypertension", "rise", "rising", "spike"}
OPPOSITES = [("low", "high"), ("type1", "type2")]
CONFLICT_PENALTY = 0.4

# بوابة الموضوع: الرسالة لازم تذكر السكر أو الضغط، ومتكونش عن حيوانات أو أسعار وشراء
TOPIC_PATTERN = re.compile(
    r"diabet|insulin|glucose|sugar|glycemi|pressure|hypertens|hypotens|\bbp\b",
    re.IGNORECASE,
)
NON_HUMAN_PATTERN = re.compile(
    r"\b(?:dog|dogs|puppy|cat|cats|kitten|pet|pets|horse|horses|cow|cows|"
    r"animal|animals|giraffe|rabbit|bird)\b",
    re.IGNORECASE,
)
COMMERCE_PATTERN = re.compile(
    r"\b(?:price|prices|cost|costs|cheap|cheaper|discount|buy|purchase|brand|brands|"
    r"pharmacy|pharmacies|shop|appointment|insurance)\b|where can i get",
    re.IGNORECASE,
)


def is_commerce(text: str) -> bool:
    return bool(COMMERCE_PATTERN.search(text))


def is_on_topic(text: str) -> bool:
    return (
        bool(TOPIC_PATTERN.search(text))
        and not NON_HUMAN_PATTERN.search(text)
        and not is_commerce(text)
    )


def stem(word: str) -> str:
    """توحيد الجمع والمفرد بشكل بسيط (kidneys -> kidney). بيتطبق على الداتا وعلى السؤال."""
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str, is_query: bool = False):
    text = normalize(text)
    for pattern, replacement in PHRASES:
        text = pattern.sub(replacement, text)
    if is_query:
        for pattern, replacement in QUERY_PHRASES:
            text = pattern.sub(replacement, text)

    tokens = []
    for word in text.split():
        base = stem(word)
        if word in WORD_MAP:
            tokens.extend(WORD_MAP[word])
        elif base in WORD_MAP:
            tokens.extend(WORD_MAP[base])
        elif word in STOP_WORDS:
            continue
        else:
            tokens.append(base)
    return tokens


def types_of(tokens):
    found = {t for t in tokens if t in TYPE_TOKENS}
    return found or {"definition"}


def query_types(text: str):
    return types_of(tokenize(text, is_query=True))


def has_content(tokens) -> bool:
    return any(t not in TYPE_TOKENS for t in tokens)


def qualifiers_of(tokens):
    """بترجّع {low, high, type1, type2} اللي موجودين في السؤال."""
    found = set()
    token_set = set(tokens)
    if LOW_WORDS & token_set:
        found.add("low")
    if HIGH_WORDS & token_set:
        found.add("high")
    for i, token in enumerate(tokens[:-1]):
        if token == "type" and tokens[i + 1] in ("1", "2"):
            found.add("type" + tokens[i + 1])
    return found


def conflicts(query_q, doc_q) -> bool:
    """True لو سؤال الداتا فيه الصفة العكس لصفة المستخدم (والمستخدم مذكرهاش)."""
    for a, b in OPPOSITES:
        if a in query_q and b not in query_q and b in doc_q:
            return True
        if b in query_q and a not in query_q and a in doc_q:
            return True
    return False


class Retriever:
    """بيدوّر على أقرب سؤال في الداتا لسؤال المستخدم (TF-IDF + cosine similarity)."""

    def __init__(self, questions, answers, qtypes=None):
        self.questions = list(questions)
        self.answers = list(answers)
        self.qtypes = list(qtypes) if qtypes is not None else [""] * len(self.questions)

        token_lists = [tokenize(q) for q in self.questions]
        self.type_sets = [types_of(t) for t in token_lists]
        self.qualifier_sets = [qualifiers_of(t) for t in token_lists]
        self.is_what_is = np.array(
            [normalize(q).startswith("what is") for q in self.questions], dtype=float
        )
        texts = [" ".join(t) for t in token_lists]

        self.word_vectorizer = TfidfVectorizer(
            analyzer="word", token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2), sublinear_tf=True
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
        )
        self.word_matrix = self.word_vectorizer.fit_transform(texts)
        self.char_matrix = self.char_vectorizer.fit_transform(texts)

    def similarities(self, text: str):
        tokens = tokenize(text, is_query=True)
        if not has_content(tokens):
            return np.zeros(len(self.questions))

        cleaned = " ".join(tokens)
        word_sim = (self.word_matrix @ self.word_vectorizer.transform([cleaned]).T).toarray().ravel()
        char_sim = (self.char_matrix @ self.char_vectorizer.transform([cleaned]).T).toarray().ravel()
        sims = 0.5 * word_sim + 0.5 * char_sim

        query_type_set = types_of(tokens)
        same_type = np.array([bool(query_type_set & ts) for ts in self.type_sets])
        sims = np.where(same_type, sims, sims * TYPE_MISMATCH_PENALTY)

        query_qualifiers = qualifiers_of(tokens)
        if query_qualifiers:
            clash = np.array([conflicts(query_qualifiers, dq) for dq in self.qualifier_sets])
            sims = np.where(clash, sims * CONFLICT_PENALTY, sims)

        if query_type_set == {"definition"}:
            sims = sims + DEFINITION_TIE_BREAK * self.is_what_is
        return np.minimum(sims, 1.0)

    def search(self, text: str, k: int = 3):
        sims = self.similarities(text)
        top = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in top]