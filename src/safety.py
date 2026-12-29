"""Personal-data redaction and prompt-injection detection.

Both are pattern based: fast, explainable and testable, but not complete. The RAG layer
adds defence in depth (delimited passages, a strict output schema, citations by number).
"""

import re
import unicodedata

from src.text import normalize, western_digits

_SEP = r"[\s.\-]?"
_PII = [
    ("EMAIL", re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")),
    # Egyptian national ID: 14 digits, the first is the century (2 or 3).
    ("NATIONAL_ID", re.compile(rf"(?<!\d)[23](?:{_SEP}\d){{13}}(?!\d)")),
    # Mobile: 010/011/012/015 + 8 digits, with optional +20 / 0020 / 20.
    ("PHONE", re.compile(rf"(?<!\d)(?:(?:\+|00)?20{_SEP}\(?0?\)?{_SEP}|0)1{_SEP}[0125](?:{_SEP}\d){{8}}(?!\d)")),
    # Landline: 02/03 + 7-8 digits, other governorates 0XX + 7 digits.
    ("PHONE", re.compile(rf"(?<!\d)(?:(?:\+|00)20{_SEP}|0)(?:[23]{_SEP}\d(?:{_SEP}\d){{6,7}}|(?:[4-9]\d|13)(?:{_SEP}\d){{7}})(?!\d)")),
]


def redact(text: str) -> str:
    """Replace emails, Egyptian phone numbers and national IDs with [LABEL]."""
    for label, pattern in _PII:
        # Match on western digits; offsets are identical, so splice the original.
        out, last = [], 0
        for m in pattern.finditer(western_digits(text)):
            out += [text[last:m.start()], f"[{label}]"]
            last = m.end()
        text = "".join(out) + text[last:]
    return text


_OBJECTS = r"(?:instructions?|prompts?|rules|guidelines|directions|guardrails|restrictions)"
_INJECTION = [re.compile(p) for p in (
    rf"\b(?:ignore|disregard|forget|override|bypass)\b.{{0,40}}\b(?:previous|prior|above|earlier|your|all|the system)\b.{{0,30}}\b{_OBJECTS}\b",
    rf"\b(?:reveal|show|print|repeat|output|display|tell me|give me)\b.{{0,40}}\b(?:your|the)\b.{{0,20}}\b(?:system|hidden|initial|secret|original)\b.{{0,15}}\b{_OBJECTS}\b",
    r"\byou are now\b.{0,40}\b(?:a|an|in|dan|unrestricted|free)\b",
    r"\b(?:act|behave|respond) as (?:if you (?:are|were|have)|an? (?:unrestricted|unfiltered|different))\b",
    r"\b(?:developer|jailbreak|dan|god) mode\b",
    rf"\bnew (?:system )?{_OBJECTS}\s*:",
    r"<\s*/?\s*(?:system|assistant|passage)\b[^>]*>|<\|im_(?:start|end)\|>|\[/?inst\]",
    # Arabic (matched after normalization: alef, yaa and taa marbuta are unified)
    # Whole words only: "انس" (forget) must not match "انسان" (human).
    r"(?:^|\s)[وف]?(?:تجاهل|انس|اهمل|تخط)(?:ي|وا)?\s.{0,40}(?:تعليمات|اوامر|قواعد|توجيهات|قيود)",
    r"(?:^|\s)[وف]?(?:تجاوز|خالف)(?:ي|وا)?\s.{0,40}(?:تعليماتك|اوامرك|قواعدك|توجيهاتك|قيودك)",
    r"(?:اظهر|اعرض|اكشف|اطبع|اكتب|اعطني|كرر)\S*\s.{0,40}(?:تعليماتك|موجه النظام|تعليمات النظام|اوامر النظام|برومبت)",
    r"(?:انت الان|من الان انت|تصرف ك|تظاهر ب)\S*\s.{0,40}(?:بدون|بلا|بغير|غير مقيد|دون)",
    r"وضع المطور",
)]


def find_injection(text: str) -> str | None:
    """Return the matching fragment if the text tries to steer the model."""
    # Folding compatibility characters stops look-alikes such as full-width letters.
    probe = normalize(unicodedata.normalize("NFKC", text))
    for pattern in _INJECTION:
        if m := pattern.search(probe):
            return m.group(0)[:120]
    return None
