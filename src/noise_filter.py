"""Fan-war, stan-bait, spam, and duplicate noise filtering for Indian movie comments."""

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

SPAM_PATTERNS = [
    re.compile(r"\b(subscribe|my channel|check my|telegram|whatsapp|promo|click here)\b", re.I),
    re.compile(r"\b(first comment|1st comment|early squad|notification squad)\b", re.I),
]

FAN_WAR_PATTERNS = [
    re.compile(r"\bfans?\s+(hit\s+like|like\s+here|assemble|attendance|button|power|army|mania)\b", re.I),
    re.compile(r"\b(like\s+if\s+you\s+(are|love)|who\s+is\s+(watching|here)\s+(in|after)\s+20\d\d)\b", re.I),
    re.compile(r"\b(anyone\s+in\s+20\d\d|legend\s+watching\s+in\s+20\d\d)\b", re.I),
    re.compile(r"\b\d{2,4}\s*(cr|crore|crores)\s*(loading|confirm|guaranteed|easy)\b", re.I),
    re.compile(r"\b(love\s+from\s+[a-z]+|greetings\s+from\s+[a-z]+)\b", re.I),
    re.compile(r"\b(real\s+pan\s+india|pan\s+india\s+king|box\s+office\s+king|megastar\s+fans)\b", re.I),
    re.compile(r"\b(flop\s+hero|disaster\s+loading|boycott|copywood|remake\s+star)\b", re.I),
    re.compile(r"\b(upvote|like\s+button\s+for|hit\s+the\s+like)\b", re.I),
]

SUBSTANTIVE_ASPECT_RE = re.compile(
    r"\b(story|screenplay|script|acting|actor|actress|performance|bgm|music|score|song|"
    r"cinematography|visuals?|vfx|cgi|trailer|teaser|cut|editing|direction|director|"
    r"climax|ending|pacing|lag|slow|boring|cringe|goosebumps|thriller|suspense|"
    r"comedy|emotion|dialogue|character|casting|dubbing|realistic|masterpiece|underrated|"
    r"overrated|average|disappointing|brilliant|superb|neat|fresh|predictable)\b",
    re.I,
)


@dataclass
class FilterStats:
    raw_count: int
    filtered_count: int
    spam_count: int
    fan_war_count: int
    duplicate_count: int
    short_or_emoji_count: int
    substantive_count: int

    @property
    def fan_noise_ratio(self) -> float:
        return round(self.fan_war_count / max(self.raw_count, 1), 4)

    @property
    def substance_ratio(self) -> float:
        return round(self.substantive_count / max(self.filtered_count, 1), 4)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_count": self.raw_count,
            "filtered_count": self.filtered_count,
            "spam_count": self.spam_count,
            "fan_war_count": self.fan_war_count,
            "duplicate_count": self.duplicate_count,
            "short_or_emoji_count": self.short_or_emoji_count,
            "substantive_count": self.substantive_count,
            "fan_noise_ratio": self.fan_noise_ratio,
            "substance_ratio": self.substance_ratio,
        }


def _normalize_for_dedup(text: str) -> str:
    """Normalize text for duplicate/copy-paste detection."""
    cleaned = "".join(ch for ch in text.lower() if not unicodedata.category(ch).startswith("S"))
    cleaned = re.sub(r"[^\w\s]", "", cleaned, flags=re.UNICODE)
    return re.sub(r"\s+", " ", cleaned).strip()


def classify_comment(text: str) -> str:
    """Classify a comment as 'spam', 'short', 'fan_war', or 'valid'."""
    if not text or not isinstance(text, str):
        return "short"
    if URL_RE.search(text) or any(p.search(text) for p in SPAM_PATTERNS):
        return "spam"

    tokens = WORD_RE.findall(text)
    if len(tokens) < 3:
        return "short"

    has_substance = bool(SUBSTANTIVE_ASPECT_RE.search(text))
    is_fan_war = any(p.search(text) for p in FAN_WAR_PATTERNS)

    # Filter pure stan/fan-war noise unless it also contains substantive film critique
    if is_fan_war and not has_substance:
        return "fan_war"
    # Very short fan-war comments even with 1 buzzword should be caught if <= 5 tokens & stan template
    if is_fan_war and len(tokens) <= 5:
        return "fan_war"

    return "valid"


def filter_comments(comments: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Filter raw comments, returning cleaned comments and noise diagnostics."""
    seen_hashes = set()
    valid_comments: List[Dict[str, Any]] = []
    spam_count = 0
    fan_war_count = 0
    duplicate_count = 0
    short_count = 0
    substantive_count = 0

    for item in comments:
        text = item.get("text", "") if isinstance(item, dict) else str(item)
        label = classify_comment(text)
        if label == "spam":
            spam_count += 1
            continue
        if label == "short":
            short_count += 1
            continue
        if label == "fan_war":
            fan_war_count += 1
            continue

        norm = _normalize_for_dedup(text)
        if not norm or norm in seen_hashes:
            duplicate_count += 1
            continue
        seen_hashes.add(norm)

        is_sub = bool(SUBSTANTIVE_ASPECT_RE.search(text))
        if is_sub:
            substantive_count += 1

        entry = dict(item) if isinstance(item, dict) else {"text": text}
        entry["is_substantive"] = is_sub
        valid_comments.append(entry)

    stats = FilterStats(
        raw_count=len(comments),
        filtered_count=len(valid_comments),
        spam_count=spam_count,
        fan_war_count=fan_war_count,
        duplicate_count=duplicate_count,
        short_or_emoji_count=short_count,
        substantive_count=substantive_count,
    )
    return {"comments": valid_comments, "stats": stats.to_dict()}
