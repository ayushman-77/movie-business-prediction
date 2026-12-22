"""Configuration constants, language tiers, and paths."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

DEFAULT_TMDB_CSV = (
    Path.home()
    / ".cache"
    / "kagglehub"
    / "datasets"
    / "asaniczka"
    / "tmdb-movies-dataset-2023-930k-movies"
    / "versions"
    / "1119"
    / "TMDB_movie_dataset_v11.csv"
)

# ISO 639-1 / TMDB language codes for Indian cinema
TIER_1_LANGUAGES = ("te", "ta", "ml", "kn")  # Telugu, Tamil, Malayalam, Kannada
TIER_2_LANGUAGES = ("mr", "bn", "pa", "gu")  # Marathi, Bengali, Punjabi, Gujarati
TIER_3_LANGUAGES = (
    "or",  # Odia
    "as",  # Assamese
    "bho",  # Bhojpuri
    "tcy",  # Tulu
    "kok",  # Konkani
    "mni",  # Manipuri
    "ne",  # Nepali (Indian productions)
    "ur",  # Urdu
    "sa",  # Sanskrit
    "sd",  # Sindhi
    "ks",  # Kashmiri
    "mai",  # Maithili
    "doi",  # Dogri
    "sat",  # Santali
)

NON_HINDI_INDIAN_LANGUAGES = TIER_1_LANGUAGES + TIER_2_LANGUAGES + TIER_3_LANGUAGES
ALL_INDIAN_LANGUAGES = ("hi",) + NON_HINDI_INDIAN_LANGUAGES

LANGUAGE_NAMES = {
    "hi": "Hindi",
    "te": "Telugu",
    "ta": "Tamil",
    "ml": "Malayalam",
    "kn": "Kannada",
    "mr": "Marathi",
    "bn": "Bengali",
    "pa": "Punjabi",
    "gu": "Gujarati",
    "or": "Odia",
    "as": "Assamese",
    "bho": "Bhojpuri",
    "tcy": "Tulu",
    "kok": "Konkani",
    "mni": "Manipuri",
    "ne": "Nepali",
    "ur": "Urdu",
    "sa": "Sanskrit",
    "sd": "Sindhi",
    "ks": "Kashmiri",
    "mai": "Maithili",
    "doi": "Dogri",
    "sat": "Santali",
}

# Post-release TMDB columns that must NEVER be used as pre-release predictors
POST_RELEASE_LEAKAGE_COLS = ("popularity", "vote_count", "vote_average", "revenue")


def get_language_tier(lang_code: str) -> str:
    """Return the market tier label for an Indian language code."""
    if lang_code == "hi":
        return "Hindi"
    if lang_code in TIER_1_LANGUAGES:
        return "Tier_1_South"
    if lang_code in TIER_2_LANGUAGES:
        return "Tier_2_Mid"
    if lang_code in TIER_3_LANGUAGES:
        return "Tier_3_Niche"
    return "Other_India_CoProd"
