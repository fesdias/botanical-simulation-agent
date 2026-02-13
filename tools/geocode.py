"""
Geocode a place name to (latitude, longitude).

Uses Open-Meteo Geocoding API (no API key). Optional LLM fallback via Gemini
when the API returns no results or for ambiguous names.
"""

from __future__ import annotations

import os
import re
from typing import Optional

try:
    import requests
except ImportError:
    requests = None  # type: ignore

# Open-Meteo Geocoding API (no key required)
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"


def geocode_place(
    place_name: str,
    *,
    count: int = 5,
) -> tuple[float, float, str] | None:
    """
    Resolve a place name to (latitude, longitude) and a display name.

    Uses Open-Meteo Geocoding API. Returns the first result, or None if no
    results or on error.

    Returns:
        (lat, lon, display_name) or None
    """
    if not place_name or len(place_name.strip()) < 2:
        return None
    if requests is None:
        return None

    params = {"name": place_name.strip(), "count": max(1, min(count, 10))}
    try:
        resp = requests.get(GEOCODE_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return None

    results = data.get("results")
    if not results:
        return None

    first = results[0]
    lat = float(first.get("latitude"))
    lon = float(first.get("longitude"))
    name = first.get("name", place_name)
    country = first.get("country", "")
    display = f"{name}, {country}" if country else name
    return (lat, lon, display)


def geocode_place_with_llm_fallback(
    place_name: str,
    *,
    gemini_api_key: str | None = None,
) -> tuple[float, float, str] | None:
    """
    Resolve place name to (lat, lon, display_name). Tries Open-Meteo first,
    then asks Gemini for approximate coordinates if the API returns nothing.
    """
    result = geocode_place(place_name)
    if result is not None:
        return result

    api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None

    try:
        from google import genai as genai_client
        from google.genai import types as genai_types
    except ImportError:
        return None

    prompt = (
        f'What are the approximate latitude and longitude for the place: "{place_name}"? '
        "Reply with exactly two numbers on one line, separated by a comma: latitude, longitude. "
        "Use WGS84 (e.g. Paris: 48.8566, 2.3522). No other text."
    )
    try:
        client = genai_client.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                temperature=0,
                max_output_tokens=64,
            ),
        )
        text = (response.text or "").strip()
        # Parse "48.8566, 2.3522" or "48.86, 2.35"
        match = re.search(r"(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)", text)
        if match:
            lat = float(match.group(1))
            lon = float(match.group(2))
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                return (lat, lon, place_name)
    except Exception:
        pass
    return None


def resolve_place_to_coordinates(
    place_name: str,
    *,
    use_llm_fallback: bool = True,
    gemini_api_key: str | None = None,
) -> tuple[float, float, str] | None:
    """
    Resolve a place name to (lat, lon, display_name). Tries geocoding API first;
    if use_llm_fallback is True and API returns nothing, tries Gemini.
    """
    result = geocode_place(place_name)
    if result is not None:
        return result
    if use_llm_fallback:
        return geocode_place_with_llm_fallback(
            place_name, gemini_api_key=gemini_api_key
        )
    return None
