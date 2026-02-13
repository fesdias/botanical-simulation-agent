"""
Street View environment image downloader.

Fetches a reference image of a geo-location from Google Street View for use
by Agent 3 (Visual Synthesis) so the generated plant can match the real environment.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

try:
    import requests
except ImportError:
    requests = None  # type: ignore


def download_street_view(
    api_key: str,
    lat: float,
    lng: float,
    folder: str | Path = "env_images",
    *,
    size: str = "1024x1024",
    fov: int = 90,
    pitch: int = 0,
    heading: Optional[int] = None,
) -> Optional[str]:
    """
    Download a Street View image for the given coordinates.

    Uses Google Street View Static API:
    1. Metadata call (free) to check if imagery exists.
    2. Image download if available.

    Args:
        api_key: Google Cloud API key with Street View Static API enabled.
        lat: Latitude.
        lng: Longitude.
        folder: Directory to save the image (created if missing).
        size: Image size, e.g. "1024x1024".
        fov: Field of view (1–120).
        pitch: Pitch (-90 to 90).
        heading: Compass direction 0–360 (optional).

    Returns:
        Path to the saved image file, or None if no Street View available or on error.
    """
    if requests is None:
        raise ImportError("Install 'requests' to use Street View download: pip install requests")

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    location = f"{lat},{lng}"
    filename = folder / f"loc_{lat}_{lng}.jpg"

    # 1. Check metadata first (free call)
    meta_url = "https://maps.googleapis.com/maps/api/streetview/metadata"
    meta_params = {"key": api_key, "location": location}

    try:
        meta_response = requests.get(meta_url, params=meta_params, timeout=10)
        meta_data = meta_response.json()
    except Exception as e:
        print(f"Street View metadata error: {e}")
        return None

    if meta_data.get("status") != "OK":
        print(f"No Street View available for {location} (Status: {meta_data.get('status')})")
        return None

    print(f"Street View found (Date: {meta_data.get('date', 'N/A')}). Downloading...")

    # 2. Download image
    img_url = "https://maps.googleapis.com/maps/api/streetview"
    img_params = {
        "key": api_key,
        "location": location,
        "size": size,
        "fov": fov,
        "pitch": pitch,
    }
    if heading is not None:
        img_params["heading"] = heading

    try:
        img_response = requests.get(img_url, params=img_params, timeout=15)
        if img_response.status_code == 200:
            filename.write_bytes(img_response.content)
            print(f"Saved: {filename}")
            return str(filename)
    except Exception as e:
        print(f"Street View download error: {e}")
    return None


def get_env_image_for_location(
    lat: float,
    lon: float,
    output_dir: str | Path,
    api_key: Optional[str] = None,
) -> Optional[str]:
    """
    Convenience wrapper: get environment image path, using API key from
    GOOGLE_STREET_VIEW_API_KEY if api_key is not provided.

    Returns path to image file or None.
    """
    key = api_key or os.environ.get("GOOGLE_STREET_VIEW_API_KEY")
    if not key:
        print("Street View skipped: set GOOGLE_STREET_VIEW_API_KEY or pass api_key.")
        return None
    folder = Path(output_dir) / "env_images"
    return download_street_view(key, lat, lon, folder=folder)
