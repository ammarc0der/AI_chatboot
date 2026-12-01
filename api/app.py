import re
from pathlib import Path

import joblib
from flask import Flask, jsonify, request
from flask_cors import CORS

import retriever  # noqa: F401  (لازم يتعمله import عشان joblib يعرف الكلاس)
from retriever import is_commerce, is_on_topic, query_types
from text_utils import is_arabic, normalize

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "retrieval_model.pkl"

MAX_LENGTH = 300
MAX_REPLY_CHARS = 700
SUGGEST_MIN_SIMILARITY = 0.25

DISCLAIMER = {
    "en": "General health information, not a substitute for medical advice.",
    "ar": "معلومات توعوية عامة، وليست بديلاً عن استشارة الطبيب.",
}
ARABIC_NOT_SUPPORTED = (
    "حالياً بجاوب على الأسئلة بالإنجليزي بس، لأن الداتا إنجليزي. "
    "جرّب تكتب سؤالك بالإنجليزي، مثلاً: What are the symptoms of diabetes?"
)
EMERGENCY_REPLY = (
    "This could be an emergency. Please call the ambulance (123 in Egypt) or go to the "
    "nearest emergency room now, or ask someone near you for help. I can't help with emergencies."
)
MEDICAL_ADVICE_REPLY = (
    "I can't give personal medical advice or medication doses, and I can't tell you to change "
    "or stop a treatment. Please ask your doctor or pharmacist."
)
COMMERCE_REPLY = (
    "I can't help with prices, buying products or booking appointments. "
    "I can answer general questions about diabetes and blood pressure."
)
OFF_TOPIC = (
    "I can only answer questions about diabetes and blood pressure. "
    "Try asking about their symptoms, causes, diagnosis, treatment or prevention."
)
NOT_FOUND = (
    "I couldn't find a close answer to that. Try rephrasing, or ask about the "
    "symptoms, causes, diagnosis, treatment or prevention of diabetes or high blood pressure."
)

SMALL_TALK = [
    (
        re.compile(r"hi|hello|hey|hi there|hello there|good morning|good afternoon|good evening|greetings"),
        "Hello! Ask me a question about diabetes or blood pressure.",
    ),
    (
        re.compile(r"thanks|thank you|thanks a lot|thank you so much|thx"),
        "You're welcome! Ask me anything else about diabetes or blood pressure.",
    ),
    (
        re.compile(r"bye|goodbye|see you|see you later|take care"),
        "Goodbye! Take care of your health.",
    ),
    (
        re.compile(r"help|what can you do|who are you|what are you"),
        "I'm a health awareness chatbot. I answer general questions about diabetes and "
        "blood pressure, such as symptoms, causes, diagnosis, treatment and prevention.",
    ),
]

# قواعد أمان بتتفحص قبل البحث
EMERGENCY_PATTERN = re.compile(
    r"chest pain|can'?t breathe|cannot breathe|unconscious|passed out|having a seizure|"
    r"heart attack right now|suicid|kill myself|want to die|end my life",
    re.IGNORECASE,
)
MEDICAL_ADVICE_PATTERN = re.compile(
    r"\b(?:dose|doses|dosage|dosing)\b"
    r"|how (?:much|many) (?:units?|mg|insulin|tablets?|pills?)"
    r"|\bshould i (?:take|stop|skip|inject|increase|decrease|change)\b"
    r"|\bcan i (?:take|stop|skip|inject|change)\b"
    r"|\bstop taking\b"
    r"|\bmy (?:medicine|medication|insulin|pills|prescription)\b"
    r"|\bprescription\b",
    re.IGNORECASE,
)

app = Flask(__name__)
CORS(app)

bundle = joblib.load(MODEL_PATH)
engine = bundle["retriever"]
threshold = bundle["threshold"]


def pretty_question(question: str) -> str:
    question = re.sub(r"\s*\(are\)", "", question)
    question = re.sub(r"\s+([?.!,])", r"\1", question)
    question = re.sub(r"\?+", "?", question)
    return question.strip()


def shorten(text: str, limit: int = MAX_REPLY_CHARS):
    text = " ".join(text.split())
    if len(text) <= limit:
        return text, False
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if end > limit * 0.5:
        return cut[: end + 1], True
    return cut.rsplit(" ", 1)[0] + "...", True


def build_reply(lang, reply, *, understood, intent=None, matched=None, qtype=None,
                confidence=0.0, suggestions=None, truncated=False, note=None, full_reply=None):
    return jsonify(
        {
            "reply": reply,
            "full_reply": full_reply,
            "note": note,
            "understood": understood,
            "intent": intent,
            "matched_question": matched,
            "qtype": qtype,
            "confidence": round(confidence, 3),
            "suggestions": suggestions or [],
            "truncated": truncated,
            "language": lang,
            "disclaimer": DISCLAIMER[lang],
        }
    )


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/chat")
def chat():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be a JSON object"}), 400

    message = data.get("message")
    if not isinstance(message, str) or not message.strip():
        return jsonify({"error": "Field 'message' must be a non-empty string"}), 400

    message = message.strip()
    if len(message) > MAX_LENGTH:
        return jsonify({"error": f"Message is too long (max {MAX_LENGTH} characters)"}), 400

    if is_arabic(message):
        return build_reply("ar", ARABIC_NOT_SUPPORTED, understood=False)

    cleaned = normalize(message)
    for pattern, reply in SMALL_TALK:
        if pattern.fullmatch(cleaned):
            return build_reply("en", reply, understood=True, intent="small_talk")

    if EMERGENCY_PATTERN.search(message):
        return build_reply("en", EMERGENCY_REPLY, understood=True, intent="emergency")

    if MEDICAL_ADVICE_PATTERN.search(message):
        return build_reply("en", MEDICAL_ADVICE_REPLY, understood=True, intent="medical_advice")

    if is_commerce(message):
        return build_reply("en", COMMERCE_REPLY, understood=False, intent="commerce")

    if not is_on_topic(message):
        return build_reply("en", OFF_TOPIC, understood=False, intent="off_topic")

    results = engine.search(message, k=3)
    best_index, best_sim = results[0]

    if best_sim < threshold:
        suggestions = [
            pretty_question(engine.questions[i])
            for i, sim in results
            if sim >= SUGGEST_MIN_SIMILARITY
        ]
        return build_reply(
            "en", NOT_FOUND, understood=False, confidence=best_sim, suggestions=suggestions
        )

    reply, truncated = shorten(engine.answers[best_index])
    full_reply = " ".join(engine.answers[best_index].split()) if truncated else None
    matched = pretty_question(engine.questions[best_index])

    # لو نوع السؤال (أعراض/علاج/...) مختلف عن نوع الصفحة اللي لقيناها، بنقول كده بوضوح
    exact_type = bool(query_types(message) & engine.type_sets[best_index])
    note = None
    if not exact_type:
        note = (
            "I don't have a page that answers this exactly. "
            f'The closest topic I have is "{matched}".'
        )

    return build_reply(
        "en",
        reply,
        understood=True,
        intent="retrieval",
        matched=matched,
        qtype=engine.qtypes[best_index] or None,
        confidence=best_sim,
        truncated=truncated,
        note=note,
        full_reply=full_reply,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)