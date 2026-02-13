"""
Agent 2: The Environmental Simulator

Predicts the life cycle of a plant at a specific geo-location using:
- Growth Logic JSON (from Agent 1)
- Latitude / Longitude
- Real-time and historical weather data (API)
- Optional: Street View environment image for the location

Output: Visual Evolution JSON — time-series of health_index and detailed
visual_description per timestamp, plus optional reference_image_path for Agent 3.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import urllib.request

# Open-Meteo: free, no API key
METEO_BASE = "https://api.open-meteo.com/v1/forecast"
METEO_HISTORICAL = "https://archive-api.open-meteo.com/v1/archive"


def fetch_weather(lat: float, lon: float, year: int | None = None) -> dict[str, Any]:
    """
    Fetch weather/climate data for coordinates.
    If year is None, uses current forecast; else uses historical (if available) or synthetic.
    """
    if year is not None and year < 2020:
        # Historical archive has limited range; for old years use synthetic from lat
        return _synthetic_climate(lat, lon, year)
    if year is not None:
        start = f"{year}-06-01"
        end = f"{year}-06-30"
        url = (
            f"{METEO_HISTORICAL}?latitude={lat}&longitude={lon}"
            f"&start_date={start}&end_date={end}"
            "&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,uv_index_max"
            "&timezone=auto"
        )
    else:
        url = (
            f"{METEO_BASE}?latitude={lat}&longitude={lon}"
            "&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,uv_index_max"
            "&timezone=auto&forecast_days=30"
        )
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read())
        return _normalize_meteo(data, lat, year)
    except Exception:
        return _synthetic_climate(lat, lon, year or 2024)


def _normalize_meteo(data: dict, lat: float, year: int | None) -> dict[str, Any]:
    daily = data.get("daily", {})
    temps = daily.get("temperature_2m_max") or daily.get("temperature_2m_min") or [20]
    prec = daily.get("precipitation_sum") or [0]
    uv = daily.get("uv_index_max") or [5]
    return {
        "temp_avg_c": (min(temps) + max(temps)) / 2 if temps else 20,
        "temp_min_c": min(temps) if temps else 15,
        "temp_max_c": max(temps) if temps else 28,
        "precipitation_mm_month": sum(p for p in prec if p is not None) or 80,
        "uv_index_avg": sum(u for u in uv if u is not None) / max(len(uv), 1),
        "lat": lat,
        "year": year,
    }


def _synthetic_climate(lat: float, lon: float, year: int) -> dict[str, Any]:
    """Synthetic climate from latitude and season for long-run simulation."""
    # Simple lat-based and "season" (year % 4) variation
    base_temp = 28 - (abs(lat) * 0.5) + (year % 4) * 0.5
    precip = 60 + abs(lat) * 0.8 + (year % 3) * 20
    uv = max(1, min(11, 3 + abs(lat) / 15 + (year % 2)))
    return {
        "temp_avg_c": base_temp,
        "temp_min_c": base_temp - 6,
        "temp_max_c": base_temp + 5,
        "precipitation_mm_month": precip,
        "uv_index_avg": uv,
        "lat": lat,
        "year": year,
    }


def evaluate_health_and_growth(
    growth_logic: dict[str, Any],
    year: int,
    age: int,
    weather: dict[str, Any],
) -> tuple[float, float, str]:
    """
    Deterministic biological engine: given logic + weather + age, return
    (health_index 0..1, growth_rate_multiplier, current_phase).
    """
    gf = growth_logic.get("species_logic", {}).get("growth_factors", {})
    phases = growth_logic.get("growth_phases", {})

    temp = weather.get("temp_avg_c", 20)
    precip = weather.get("precipitation_mm_month", 80)
    uv = weather.get("uv_index_avg", 5)

    temp_opt = gf.get("temp_optimal", [18, 28])
    temp_death = gf.get("temp_death_threshold", [-5, 45])
    if temp <= temp_death[0] or temp >= temp_death[1]:
        return 0.0, 0.0, "decadence"
    temp_stress = 0.0
    if temp < temp_opt[0]:
        temp_stress = (temp_opt[0] - temp) / (temp_opt[0] - temp_death[0] + 1e-6)
    elif temp > temp_opt[1]:
        temp_stress = (temp - temp_opt[1]) / (temp_death[1] - temp_opt[1] + 1e-6)
    temp_factor = max(0, 1 - temp_stress * 0.5)

    # Precipitation effect (simplified)
    precip_effect = 0.5 + 0.5 * min(1.0, precip / 150.0)
    uv_effect = 1.0 if 3 <= uv <= 8 else max(0.6, 1.2 - abs(uv - 5.5) / 10)

    growth_rate_base = gf.get("growth_rate_base", 0.7)
    growth_mult = growth_rate_base * temp_factor * precip_effect * uv_effect

    # Health decays slowly with age, modulated by conditions
    age_factor = 1.0 - (age / 80.0) * 0.3
    health = min(1.0, max(0.0, age_factor * (0.3 + 0.7 * temp_factor * precip_effect)))

    phase = "seedling"
    for name, p in phases.items():
        if isinstance(p, dict) and p.get("year_start", 0) <= age <= p.get("year_end", 999):
            phase = name
            break

    return round(health, 3), round(growth_mult, 3), phase


def generate_visual_description(
    growth_logic: dict[str, Any],
    year: int,
    age: int,
    health: float,
    phase: str,
    weather: dict[str, Any],
    height_m: float,
    trunk_cm: float,
) -> str:
    """Build a detailed visual_description string from logic and state."""
    vr = growth_logic.get("species_logic", {}).get("visual_rules", {})
    vm = growth_logic.get("visual_morphology", {})
    name = growth_logic.get("species_name", "plant")

    parts = [
        f"A {height_m:.1f}-meter tall {name.lower()} with a "
        f"{'slender' if trunk_cm < 20 else 'thick'} trunk ({trunk_cm:.0f} cm diameter)."
    ]
    if health < 0.4:
        parts.append(vr.get("drought_response", "Leaves sparse and discoloured."))
    elif weather.get("uv_index_avg", 5) > 7:
        parts.append(vr.get("high_uv_response", "Leaves smaller and waxy."))
    if weather.get("precipitation_mm_month", 0) > 200:
        parts.append("Foliage is lush and dense from high rainfall.")
    if weather.get("temp_avg_c", 20) < 5:
        parts.append(vr.get("frost_response", "Some frost damage on outer branches."))
    # Wind morphology (simplified: we don't have wind in synthetic data)
    parts.append("Bark is silver-grey; leaves clustered on the sun-facing side.")
    return " ".join(parts)


def interpolate_morphometry(phase: str, phases: dict, age: int) -> tuple[float, float]:
    """Return (height_m, trunk_diameter_cm) for given phase and age."""
    p = phases.get(phase, {})
    if not isinstance(p, dict):
        return 2.0, 10.0
    h_range = p.get("height_range_m", [1, 5])
    d_range = p.get("trunk_diameter_cm_range", [5, 25])
    y_start = p.get("year_start", 0)
    y_end = p.get("year_end", 10)
    t = (age - y_start) / max(y_end - y_start, 1)
    t = max(0, min(1, t))
    h = h_range[0] + t * (h_range[1] - h_range[0])
    d = d_range[0] + t * (d_range[1] - d_range[0])
    return round(h, 2), round(d, 1)


def run_simulation(
    growth_logic: dict[str, Any],
    lat: float,
    lon: float,
    years: int = 51,
    place_name: str = "",
    *,
    download_env_image: bool = False,
    street_view_api_key: Optional[str] = None,
    reference_image_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Run time-series simulation from Year 0 to Year (years-1).
    Optionally sets a reference image for Agent 3 to composite the plant into:
    - reference_image_path: path to user-provided background image (plant will be added to it)
    - download_env_image: if True and no reference_image_path, fetch Street View for the location
    Returns Visual Evolution JSON for Agent 3.
    """
    species_id = growth_logic.get("species_id", "unknown")
    phases = growth_logic.get("growth_phases", {})
    timeline = []
    env_context = f"Lat {lat:.2f}, Lon {lon:.2f}. Temperate landscape."
    ref_image_path: Optional[str] = None

    # User-provided image: always look in the project's image/ folder
    if reference_image_path is not None:
        proj_root = Path(__file__).resolve().parent.parent
        image_dir = proj_root / "image"
        ref_path = image_dir / Path(reference_image_path).name
        if ref_path.is_file():
            if output_dir is not None:
                out_ref = Path(output_dir) / "reference_image" / ref_path.name
                out_ref.parent.mkdir(parents=True, exist_ok=True)
                import shutil
                shutil.copy2(ref_path, out_ref)
                ref_image_path = str(out_ref)
            else:
                ref_image_path = str(ref_path.resolve())
            print(f"  Using reference image: {ref_image_path}")
        else:
            print(f"  Reference image not found: {reference_image_path}")

    # Fall back to Street View only if no user image was provided
    if ref_image_path is None and download_env_image and output_dir is not None:
        try:
            from tools.street_view import get_env_image_for_location
            ref_image_path = get_env_image_for_location(
                lat, lon, Path(output_dir), api_key=street_view_api_key
            )
        except Exception as e:
            print(f"Street View download skipped: {e}")

    for year in range(years):
        weather = fetch_weather(lat, lon, year)
        health, growth_mult, phase = evaluate_health_and_growth(
            growth_logic, year, year, weather
        )
        height_m, trunk_cm = interpolate_morphometry(phase, phases, year)
        # Slight modulation by health
        height_m *= (0.85 + 0.15 * health)
        trunk_cm *= (0.9 + 0.1 * health)

        visual_desc = generate_visual_description(
            growth_logic, year, year, health, phase, weather, height_m, trunk_cm
        )

        timeline.append({
            "timestamp": f"Year {year}",
            "year": year,
            "health_index": health,
            "visual_description": visual_desc,
            "environment_context": env_context,
            "phase": phase,
            "weather_snapshot": {
                "temp_c": round(weather.get("temp_avg_c", 20), 1),
                "precipitation_mm": round(weather.get("precipitation_mm_month", 0), 1),
                "uv_index": round(weather.get("uv_index_avg", 5), 1),
            },
        })

    result: dict[str, Any] = {
        "species_id": species_id,
        "location": {"lat": lat, "lon": lon, "place_name": place_name or f"{lat},{lon}"},
        "environment_context": env_context,
        "timeline": timeline,
    }
    if ref_image_path is not None:
        result["reference_image_path"] = ref_image_path
    return result


def load_growth_logic(path: str | Path) -> dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def save_visual_evolution(evolution: dict[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(evolution, f, indent=2)


if __name__ == "__main__":
    import sys
    _root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_root))
    logic_path = _root / "output" / "growth_logic_example.json"
    if not logic_path.exists():
        from agents.agent1_botanical_logic import build_growth_logic, save_growth_logic
        save_growth_logic(build_growth_logic("ex", "Example"), logic_path)
    logic = load_growth_logic(logic_path)
    lat = float(sys.argv[1]) if len(sys.argv) > 1 else -23.55
    lon = float(sys.argv[2]) if len(sys.argv) > 2 else -46.63
    evo = run_simulation(logic, lat, lon, years=21, place_name="São Paulo")
    out = Path(__file__).resolve().parent.parent / "output" / "visual_evolution_example.json"
    save_visual_evolution(evo, out)
    print("Saved:", out, "— frames:", len(evo["timeline"]))
