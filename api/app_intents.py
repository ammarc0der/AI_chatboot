import random
from pathlib import Path

import joblib
from flask import Flask, jsonify, request
from flask_cors import CORS

from text_utils import is_arabic, normalize

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"

MAX_LENGTH = 300

FALLBACK_REPLY = {
    "ar": "مش متأكد من سؤالك. ممكن توضحه أكتر؟ أقدر أجاوب أسئلة عامة عن السكر وضغط الدم.",
    "en": "I'm not sure I understood. Could you rephrase? I can answer general questions about diabetes and blood pressure.",
}
DISCLAIMER = {
    "ar": "معلومات توعوية عامة، وليست بديلاً عن استشارة الطبيب.",
    "en": "General health information, not a substitute for medical advice.",
}

app = Flask(__name__)
CORS(app)

bundle = joblib.load(MODEL_PATH)
pipeline = bundle["pipeline"]
responses = bundle["responses"]
threshold = bundle["threshold"]
classes = pipeline.named_steps["clf"].classes_


def build_reply(lang, reply, intent, confidence, understood):
    return jsonify(
        {
            "reply": reply,
            "intent": intent,
            "confidence": round(confidence, 3),
            "understood": understood,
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

    lang = "ar" if is_arabic(message) else "en"
    cleaned = normalize(message)
    if not cleaned:
        return build_reply(lang, FALLBACK_REPLY[lang], None, 0.0, False)

    probabilities = pipeline.predict_proba([cleaned])[0]
    best = int(probabilities.argmax())
    intent = str(classes[best])
    confidence = float(probabilities[best])

    if confidence < threshold:
        return build_reply(lang, FALLBACK_REPLY[lang], None, confidence, False)

    reply = random.choice(responses[intent][lang])
    return build_reply(lang, reply, intent, confidence, True)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
    