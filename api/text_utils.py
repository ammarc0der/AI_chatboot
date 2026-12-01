import re

_AR_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_ARABIC_LETTERS = re.compile(r"[\u0600-\u06FF]")
_NON_WORD = re.compile(r"[^\w\s]", re.UNICODE)
_SPACES = re.compile(r"\s+")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalize(text: str) -> str:
    """توحيد النص: حروف صغيرة، حذف التشكيل والرموز، وتوحيد الحروف العربي المتشابهة."""
    text = text.lower().strip().translate(_DIGITS)
    text = _AR_DIACRITICS.sub("", text)
    text = text.replace("\u0640", "")  # التطويل
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = _NON_WORD.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def is_arabic(text: str) -> bool:
    """True لو الرسالة فيها حروف عربي (نرد بالعربي)، غير كده نرد بالإنجليزي."""
    return bool(_ARABIC_LETTERS.search(text))