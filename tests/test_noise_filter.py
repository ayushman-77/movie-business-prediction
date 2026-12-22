"""Unit tests for fan-war, spam, and duplicate comment filtering."""

from src.noise_filter import classify_comment, filter_comments


def test_classify_comment_filters_fan_wars_and_spam():
    assert classify_comment("Check my channel https://spam.example.com") == "spam"
    assert classify_comment("🔥🔥🔥") == "short"
    assert classify_comment("Prabhas fans hit like button here") == "fan_war"
    assert classify_comment("Who is watching in 2026?") == "fan_war"
    assert classify_comment("1000 crore loading confirm") == "fan_war"
    assert classify_comment("The cinematography and BGM were brilliant, story felt fresh.") == "valid"


def test_filter_comments_deduplicates_and_tracks_ratios():
    raw = [
        {"text": "Allu Arjun fans assemble here!"},
        {"text": "Great screenplay and goosebumps BGM in the second half."},
        {"text": "Great screenplay and goosebumps BGM in the second half!"},  # near-duplicate
        {"text": "Subscribe to my telegram channel"},
        {"text": "Acting was realistic and pacing held up well."},
    ]
    res = filter_comments(raw)
    assert res["stats"]["raw_count"] == 5
    assert res["stats"]["fan_war_count"] == 1
    assert res["stats"]["spam_count"] == 1
    assert res["stats"]["duplicate_count"] == 1
    assert res["stats"]["filtered_count"] == 2
    assert res["stats"]["fan_noise_ratio"] == 0.2
    assert res["stats"]["substance_ratio"] == 1.0
