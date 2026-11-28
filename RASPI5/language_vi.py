import re

LABELS_VI = {
    "drink": "Bạn muốn uống gì?",
    "hello": "Xin chào",
    "hot": "Nóng",
    "ice": "Đá",
    "iced": "Đá",
    "thanks": "Xin cảm ơn"
}

def translate_text(text):
    text = str(text or "")
    return re.sub(
        r"(?<![a-zA-Z])(drink|hello|hot|iced|ice|thanks)(?![a-zA-Z])",
        lambda m: LABELS_VI[m.group(0).lower()],
        text,
        flags=re.IGNORECASE
    )
