"""Multilingual & regional-cinema-slang sentiment and aspect extraction."""

import re
from typing import Any, Dict, List, Optional

import numpy as np

# Regional Indian cinema slang & code-mixed sentiment lexicon (score in [-1, 1])
POSITIVE_SLANG = {
    "vera level": 0.9,
    "semma": 0.85,
    "marana mass": 0.9,
    "mass": 0.65,
    "goosebumps": 0.9,
    "blockbuster": 0.9,
    "masterpiece": 0.95,
    "kidu": 0.85,
    "poli": 0.85,
    "pwoli": 0.85,
    "adirs": 0.8,
    "keek": 0.75,
    "superb": 0.85,
    "brilliant": 0.9,
    "fantastic": 0.85,
    "awesome": 0.85,
    "amazing": 0.85,
    "mindblowing": 0.9,
    "bhari": 0.8,
    "mast": 0.75,
    "jhakaas": 0.85,
    "fire": 0.7,
    "banger": 0.8,
    "chills": 0.8,
    "fresh": 0.7,
    "realistic": 0.75,
    "cult": 0.75,
    "theatre": 0.5,
}

NEGATIVE_SLANG = {
    "rod": -0.85,
    "cringe": -0.85,
    "lag": -0.75,
    "disaster": -0.9,
    "flop": -0.85,
    "boring": -0.8,
    "waste": -0.85,
    "headache": -0.85,
    "disappointing": -0.75,
    "disappointed": -0.75,
    "predictable": -0.6,
    "trash": -0.9,
    "garbage": -0.9,
    "pathetic": -0.9,
    "overacting": -0.75,
    "routine": -0.55,
    "average": -0.15,
    "copy": -0.65,
    "ruined": -0.8,
    "fake": -0.7,
    "slow": -0.45,
}

ASPECT_PATTERNS = {
    "bgm_music": re.compile(r"\b(bgm|music|song|songs|score|tune|soundtrack|ost)\b", re.I),
    "visuals_vfx": re.compile(r"\b(vfx|cgi|cinematography|visuals?|frames?|camera|graphics)\b", re.I),
    "story_direction": re.compile(
        r"\b(story|screenplay|script|plot|direction|director|climax|pacing|lag|writing)\b", re.I
    ),
    "acting": re.compile(r"\b(acting|actor|actress|performance|dialogue|chemistry|cast)\b", re.I),
}

_TRANSFORMER_PIPELINE = None


def _get_transformer_pipeline():
    """Lazy-load multilingual XLM-RoBERTa sentiment pipeline."""
    global _TRANSFORMER_PIPELINE
    if _TRANSFORMER_PIPELINE is None:
        from transformers import AutoTokenizer, pipeline

        model_name = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
        tok = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        _TRANSFORMER_PIPELINE = pipeline(
            "sentiment-analysis",
            model=model_name,
            tokenizer=tok,
            device=-1,
            truncation=True,
            max_length=160,
        )
    return _TRANSFORMER_PIPELINE


def lexicon_sentiment_score(text: str) -> Optional[float]:
    """Return regional cinema slang sentiment in [-1, 1] if matched, else None."""
    low = text.lower()
    scores: List[float] = []
    for phrase, val in POSITIVE_SLANG.items():
        if re.search(rf"\b{re.escape(phrase)}\b", low):
            scores.append(val)
    for phrase, val in NEGATIVE_SLANG.items():
        if re.search(rf"\b{re.escape(phrase)}\b", low):
            scores.append(val)
    if not scores:
        return None
    return float(np.clip(np.mean(scores), -1.0, 1.0))


def score_texts(
    texts: List[str],
    use_transformer: bool = True,
    batch_size: int = 32,
) -> List[float]:
    """Score a list of texts into [-1.0, 1.0] using multilingual transformer + regional slang."""
    if not texts:
        return []

    lex_scores = [lexicon_sentiment_score(t) for t in texts]

    if not use_transformer:
        return [s if s is not None else 0.0 for s in lex_scores]

    pipe = _get_transformer_pipeline()
    results = pipe(texts, batch_size=batch_size)
    label_map = {"negative": -1.0, "neutral": 0.0, "positive": 1.0, "LABEL_0": -1.0, "LABEL_1": 0.0, "LABEL_2": 1.0}

    final_scores: List[float] = []
    for res, lex in zip(results, lex_scores):
        base = label_map.get(res["label"], 0.0) * float(res["score"])
        if lex is not None:
            # Blend transformer score with regional slang signal (slang catches Tanglish/Tenglish nuances)
            blended = 0.6 * base + 0.4 * lex
            final_scores.append(float(np.clip(blended, -1.0, 1.0)))
        else:
            final_scores.append(float(np.clip(base, -1.0, 1.0)))
    return final_scores


def aggregate_movie_sentiment(
    comments: List[Dict[str, Any]],
    use_transformer: bool = True,
    shrinkage_k: float = 15.0,
    prior_sentiment: float = 0.0,
) -> Dict[str, float]:
    """Compute aggregated sentiment, polarization, Bayesian shrinkage, and aspect scores."""
    texts = [c.get("text", "") if isinstance(c, dict) else str(c) for c in comments]
    texts = [t.strip() for t in texts if t and t.strip()]

    if not texts:
        out = {
            "comment_sample_n": 0.0,
            "sent_mean": prior_sentiment,
            "sent_shrunk": prior_sentiment,
            "sent_std": 0.0,
            "sent_pos_share": 0.0,
            "sent_neg_share": 0.0,
        }
        for aspect in ASPECT_PATTERNS:
            out[f"aspect_{aspect}_share"] = 0.0
            out[f"aspect_{aspect}_sent"] = prior_sentiment
        return out

    scores = np.array(score_texts(texts, use_transformer=use_transformer), dtype=float)
    n = float(len(scores))
    mean_s = float(np.mean(scores))
    shrunk_s = float((n * mean_s + shrinkage_k * prior_sentiment) / (n + shrinkage_k))

    out = {
        "comment_sample_n": n,
        "sent_mean": round(mean_s, 4),
        "sent_shrunk": round(shrunk_s, 4),
        "sent_std": round(float(np.std(scores)), 4),
        "sent_pos_share": round(float(np.mean(scores > 0.15)), 4),
        "sent_neg_share": round(float(np.mean(scores < -0.15)), 4),
    }

    for aspect, pat in ASPECT_PATTERNS.items():
        mask = np.array([bool(pat.search(t)) for t in texts], dtype=bool)
        out[f"aspect_{aspect}_share"] = round(float(np.mean(mask)), 4)
        out[f"aspect_{aspect}_sent"] = round(float(np.mean(scores[mask])), 4) if mask.any() else prior_sentiment

    return out
