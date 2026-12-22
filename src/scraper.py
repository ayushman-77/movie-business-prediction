"""YouTube trailer metadata and comment scraper with local JSON caching."""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yt_dlp
from youtube_comment_downloader import SORT_BY_POPULAR, YoutubeCommentDownloader

from src.config import CACHE_DIR, LANGUAGE_NAMES

logger = logging.getLogger(__name__)


def _build_search_query(title: str, year: Optional[float], lang_code: str) -> str:
    """Build a targeted YouTube search query for an official movie trailer."""
    lang_name = LANGUAGE_NAMES.get(lang_code, "")
    year_str = str(int(year)) if pd.notna(year) and year > 1900 else ""
    parts = [str(title).strip(), year_str, lang_name, "official trailer"]
    return " ".join(p for p in parts if p)


def fetch_trailer_metadata(query: str) -> Optional[Dict[str, Any]]:
    """Search YouTube via yt-dlp for the top trailer match and extract stats."""
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": False,
        "noplaylist": True,
        "default_search": "ytsearch1",
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(f"ytsearch1:{query}", download=False)
            if not info:
                return None
            entries = info.get("entries") or []
            video = entries[0] if entries else info
            if not video or not video.get("id"):
                return None
            return {
                "video_id": video.get("id"),
                "webpage_url": video.get("webpage_url"),
                "trailer_title": video.get("title"),
                "channel": video.get("channel") or video.get("uploader"),
                "view_count": int(video.get("view_count") or 0),
                "like_count": int(video.get("like_count") or 0),
                "comment_count": int(video.get("comment_count") or 0),
                "duration": int(video.get("duration") or 0),
                "upload_date": video.get("upload_date"),
            }
    except Exception as exc:
        logger.warning("yt-dlp metadata fetch failed for '%s': %s", query, exc)
        return None


def fetch_youtube_comments(
    video_id: str,
    max_comments: int = 150,
) -> List[Dict[str, Any]]:
    """Fetch top popular comments for a YouTube video ID."""
    downloader = YoutubeCommentDownloader()
    comments: List[Dict[str, Any]] = []
    try:
        gen = downloader.get_comments_from_url(
            f"https://www.youtube.com/watch?v={video_id}",
            sort_by=SORT_BY_POPULAR,
        )
        for item in gen:
            text = (item.get("text") or "").strip()
            if not text:
                continue
            comments.append({
                "cid": item.get("cid"),
                "author": item.get("author"),
                "text": text,
                "votes": item.get("votes", "0"),
                "time": item.get("time"),
                "heart": bool(item.get("heart", False)),
            })
            if len(comments) >= max_comments:
                break
    except Exception as exc:
        logger.warning("Comment download failed for video %s: %s", video_id, exc)
    return comments


def scrape_movie_trailer(
    tmdb_id: int,
    title: str,
    release_year: Optional[float],
    original_language: str,
    cache_dir: Path = CACHE_DIR / "trailers",
    max_comments: int = 150,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Scrape and cache trailer metadata + comments for one movie."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{int(tmdb_id)}.json"

    if cache_file.exists() and not force_refresh:
        return json.loads(cache_file.read_text(encoding="utf-8"))

    query = _build_search_query(title, release_year, original_language)
    meta = fetch_trailer_metadata(query)
    comments: List[Dict[str, Any]] = []
    if meta and meta.get("video_id"):
        comments = fetch_youtube_comments(meta["video_id"], max_comments=max_comments)

    record = {
        "tmdb_id": int(tmdb_id),
        "title": title,
        "release_year": int(release_year) if pd.notna(release_year) else None,
        "original_language": original_language,
        "query": query,
        "trailer_found": meta is not None,
        "trailer_meta": meta or {},
        "comments": comments,
    }
    cache_file.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


def scrape_batch(
    movies_df: pd.DataFrame,
    max_movies: int = 80,
    max_comments: int = 150,
    sleep_sec: float = 0.5,
    cache_dir: Path = CACHE_DIR / "trailers",
) -> List[Dict[str, Any]]:
    """Scrape a batch of movies with caching and polite rate limiting."""
    results: List[Dict[str, Any]] = []
    subset = movies_df.head(max_movies)
    for _, row in subset.iterrows():
        cache_file = cache_dir / f"{int(row['id'])}.json"
        was_cached = cache_file.exists()
        rec = scrape_movie_trailer(
            tmdb_id=int(row["id"]),
            title=str(row["title"]),
            release_year=row.get("release_year"),
            original_language=str(row["original_language"]),
            cache_dir=cache_dir,
            max_comments=max_comments,
        )
        results.append(rec)
        if not was_cached and sleep_sec > 0:
            time.sleep(sleep_sec)
    return results
