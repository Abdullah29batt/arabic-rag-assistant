"""Chat page: streamlit run src/ui.py (talks to the API, holds no secrets of its own)"""

import html
import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
HEADERS = {"X-API-Key": key} if (key := os.getenv("API_KEY")) else {}

st.set_page_config(page_title="Policy Assistant | مساعد السياسات", page_icon="📄")
st.title("Policy Assistant | مساعد السياسات")
st.caption(
    "Answers come only from the approved documents. Not legal or medical advice.  \n"
    "الإجابات من المستندات المعتمدة فقط، ولا تُعد استشارة قانونية أو طبية."
)


def show_text(text: str, lang: str) -> None:
    """Escape everything (document text is untrusted) and set the reading direction."""
    direction = "rtl" if lang == "ar" else "ltr"
    body = html.escape(text).replace("\n", "<br>")
    st.html(f'<div dir="{direction}" style="text-align:start;line-height:1.8">{body}</div>')


def show(message: dict) -> None:
    with st.chat_message(message["role"]):
        show_text(message["text"], message["lang"])
        if message.get("citations"):
            with st.expander(f"Sources | المصادر ({len(message['citations'])})"):
                for c in message["citations"]:
                    show_text(f"{c['source']} · p. {c['page']} · {c['section']}\n{c['snippet']}…", message["lang"])
        if "confidence" in message:
            st.caption(f"Retrieval confidence: {message['confidence']:.2f}")


def is_arabic(text: str) -> bool:
    return sum("\u0621" <= ch <= "\u064a" for ch in text) > len(text) / 4


history = st.session_state.setdefault("history", [])
for m in history:
    show(m)

if question := st.chat_input("Ask in English or Arabic | اسأل بالعربية أو الإنجليزية", max_chars=2000):
    history.append({"role": "user", "text": question, "lang": "ar" if is_arabic(question) else "en"})
    show(history[-1])
    try:
        with st.spinner("Searching the documents… | جارٍ البحث"):
            r = httpx.post(f"{API_URL}/ask", json={"question": question}, headers=HEADERS, timeout=400)
        if r.is_success:
            d = r.json()
            history.append({"role": "assistant", "text": d["answer"], "lang": d["language"],
                            "citations": d["citations"], "confidence": d["confidence"]})
            show(history[-1])
        else:
            detail = r.json().get("detail", "") if "json" in r.headers.get("content-type", "") else ""
            st.error(f"The API returned an error ({r.status_code}). {detail if isinstance(detail, str) else ''}")
    except httpx.HTTPError:
        st.error(f"Cannot reach the API at {API_URL}. Is it running?")
