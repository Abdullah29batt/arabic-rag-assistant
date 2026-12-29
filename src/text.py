"""Arabic cleaning, normalization and language detection."""

import re
import unicodedata

from src.schemas import Lang

# Harakat, tanween, shadda, sukun, superscript alef, Quranic marks.
_TASHKEEL = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E8\u06EA-\u06ED]")
_TATWEEL = "\u0640"
_INVISIBLE = re.compile(r"[\u200B-\u200F\u202A-\u202E\u2060\u2066-\u2069\uFEFF\u00AD]")
_ARABIC = re.compile(r"[\u0621-\u064A]")
_LATIN = re.compile(r"[A-Za-z]")
_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def clean(text: str) -> str:
    """Safe clean-up that keeps the wording: unicode forms, invisible marks, spacing."""
    # NFKC also turns PDF presentation glyphs (e.g. the lam-alef ligature) into letters.
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text).replace(_TATWEEL, "")
    text = re.sub(r"[^\S\n]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", re.sub(r" ?\n ?", "\n", text)).strip()


def western_digits(text: str) -> str:
    """Arabic-Indic digits to 0-9. Length-preserving, so match offsets stay valid."""
    return text.translate(_DIGITS)


def normalize(text: str) -> str:
    """Lossy form for search only. Never show this to a user."""
    text = _TASHKEEL.sub("", clean(text))
    return re.sub(r"\s+", " ", western_digits(text.translate(_LETTERS))).lower().strip()


def detect_language(text: str) -> Lang:
    """Majority script. Loanwords like 'GDPR' in an Arabic sentence don't flip it."""
    return "ar" if len(_ARABIC.findall(text)) > len(_LATIN.findall(text)) else "en"
