from __future__ import annotations

import re
from pathlib import Path

from src.utils import load_json_file, short_text


class PrivacyFilter:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        payload = load_json_file(base_dir / "config" / "privacy_terms.json", default={"sensitive_terms": []})
        self.sensitive_terms = payload.get("sensitive_terms", [])

    def apply(self, text: str) -> str:
        masked = text
        masked = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", "[EMAIL]", masked)
        masked = re.sub(r"\b(?:\+?90|0)?\s?5\d{2}\s?\d{3}\s?\d{2}\s?\d{2}\b", "[PHONE]", masked)
        masked = re.sub(r"\b\d{11}\b", "[IDENTIFIER]", masked)
        masked = re.sub(r"\b[A-ZÇĞİÖŞÜ][a-zçğıöşü]+\s+[A-ZÇĞİÖŞÜ][a-zçğıöşü]+\b", "[PERSON]", masked)

        for term in self.sensitive_terms:
            masked = re.sub(re.escape(term), "[SENSITIVE_TERM]", masked, flags=re.IGNORECASE)

        return masked

    def summarize(self, text: str) -> str:
        return short_text(self.apply(text), limit=220)
