from src.text import clean, detect_language, normalize


def test_normalize_unifies_letters_and_removes_tashkeel():
    assert normalize("إِلَى الأُمَّةِ آخَر") == "الي الامه اخر"


def test_normalize_handles_tatweel_digits_and_presentation_forms():
    assert normalize("المصــرح ٢٠٢٠") == "المصرح 2020"
    assert normalize("\ufefb") == "لا"  # single lam-alef glyph, common in PDFs


def test_clean_keeps_the_original_wording():
    assert clean("المادةُ  الأولى\u200f") == "المادةُ الأولى"


def test_detect_language():
    assert detect_language("ما هو GDPR؟ وما نطاق تطبيقه") == "ar"
    assert detect_language("What does مادة mean in this law?") == "en"
