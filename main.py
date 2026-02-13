"""
Living Tree — Orchestration Pipeline

Runs the full three-agent flow:
  Agent 1 (Botanical Logic) → Growth Logic JSON
  Agent 2 (Environmental Simulator) → Visual Evolution JSON
  Agent 3 (Visual Synthesis) → Time-lapse frame assets (prompts or images)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Ensure project root on path when run as script
import sys
_root = Path(__file__).resolve().parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

# Load .env file for API keys (GEMINI_API_KEY, GOOGLE_STREET_VIEW_API_KEY, etc.)
from dotenv import load_dotenv
load_dotenv(_root / ".env")

from agents.agent1_botanical_logic import (
    build_growth_logic,
    build_growth_logic_from_sources,
    save_growth_logic,
    run_agent1_interactive,
)
from agents.agent2_environmental_simulator import (
    load_growth_logic,
    run_simulation,
    save_visual_evolution,
)
from agents.agent3_visual_synthesis import run_agent3
from agents.agent_orchestrator import run_orchestrator


def run_pipeline(
    species_id: str = "species_001",
    species_name: str = "Example Tree",
    lat: float = -23.55,
    lon: float = -46.63,
    place_name: str = "São Paulo",
    simulation_years: int = 51,
    output_dir: str | Path = "output",
    skip_agent3: bool = False,
    agent3_backend: str = "nanobanana",
    agent3_max_frames: int | None = None,
    download_env_image: bool = False,
    street_view_api_key: str | None = None,
    reference_image_path: str | Path | None = None,
    sources_dir: str | Path | None = "academic_sources",
    use_llm: bool = True,
    gemini_api_key: str | None = None,
    agent1_interactive: bool = False,
) -> dict:
    """
    Execute full pipeline and return paths to generated artifacts.

    If agent1_interactive is True, Agent 1 runs interactively: asks for additional
    guidance, shows the generated JSON, and waits for confirmation (with optional
    refinement rounds) before finalizing. Then the pipeline continues with Agent 2 and 3.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logic_path = output_dir / "growth_logic.json"
    sources_path = Path(sources_dir) if sources_dir else None

    # --- Agent 1: Growth Logic JSON ---
    if agent1_interactive:
        run_agent1_interactive(
            sources_dir=sources_path,
            species_id=species_id,
            species_name=species_name,
            use_llm=use_llm,
            gemini_api_key=gemini_api_key,
            output_path=logic_path,
        )
        growth_logic = load_growth_logic(logic_path)
    else:
        growth_logic = build_growth_logic_from_sources(
            sources_dir=sources_path,
            species_id=species_id,
            species_name=species_name,
            use_llm=use_llm,
            gemini_api_key=gemini_api_key,
        )
        save_growth_logic(growth_logic, logic_path)

    # --- Agent 2: Visual Evolution JSON (reference image or Street View) ---
    evolution = run_simulation(
        growth_logic,
        lat=lat,
        lon=lon,
        years=simulation_years,
        place_name=place_name,
        download_env_image=download_env_image,
        street_view_api_key=street_view_api_key,
        reference_image_path=reference_image_path,
        output_dir=output_dir,
    )
    evolution_path = output_dir / "visual_evolution.json"
    save_visual_evolution(evolution, evolution_path)

    reference_image_path = evolution.get("reference_image_path")
    result = {
        "growth_logic_path": str(logic_path),
        "visual_evolution_path": str(evolution_path),
        "timeline_frames": len(evolution.get("timeline", [])),
    }
    if reference_image_path:
        result["env_image_path"] = reference_image_path

    # --- Agent 3: Visual Synthesis (optional) ---
    if not skip_agent3:
        frames_dir = output_dir / "timelapse_frames"
        frame_paths = run_agent3(
            evolution_path,
            frames_dir,
            backend=agent3_backend,
            reference_image_path=reference_image_path,
            max_frames=agent3_max_frames,
        )
        result["frame_paths"] = [str(p) for p in frame_paths]

    return result


def main():
    # With no arguments: run interactive orchestrator (guided step-by-step)
    if len(sys.argv) == 1:
        run_orchestrator(run_pipeline)
        return

    parser = argparse.ArgumentParser(description="Living Tree — Three-Agent Botanical Simulation")
    parser.add_argument("--species-id", default="species_001", help="Species identifier")
    parser.add_argument("--species-name", default="Example Tree", help="Species name")
    parser.add_argument("--lat", type=float, default=None, help="Latitude (optional if --place is given)")
    parser.add_argument("--lon", type=float, default=None, help="Longitude (optional if --place is given)")
    parser.add_argument("--place", default="São Paulo", help="Place name (coordinates are looked up if --lat/--lon not set)")
    parser.add_argument("--years", type=int, default=21, help="Simulation years (0 to N)")
    parser.add_argument("--output-dir", default="output", help="Output directory")
    parser.add_argument("--skip-agent3", action="store_true", help="Do not run Visual Synthesis")
    parser.add_argument("--agent3-only", action="store_true", help="Run only Agent 3 (image generator); requires output/visual_evolution.json from a previous run")
    parser.add_argument("--agent3-backend", default="nanobanana", choices=["nanobanana", "placeholder", "openai", "local"], help="Image generator: nanobanana (Gemini, default), placeholder, openai, local")
    parser.add_argument("--agent3-max-frames", type=int, default=None, help="Limit frames for Agent 3")
    parser.add_argument("--download-env-image", action="store_true", help="Download Street View image for location (for Agent 3 reference)")
    parser.add_argument("--street-view-api-key", default=None, help="Google Street View API key (or set GOOGLE_STREET_VIEW_API_KEY)")
    parser.add_argument("--reference-image", default=None, help="Filename in image/ folder — plant will be added to it (overrides Street View)")
    parser.add_argument("--sources-dir", default=None, help="(Unused — Agent 1 uses LLM only)")
    parser.add_argument("--no-llm", action="store_true", help="Disable Gemini LLM in Agent 1 (use only species_config.json and defaults)")
    parser.add_argument("--gemini-api-key", default=None, help="Gemini API key (or set GEMINI_API_KEY)")
    parser.add_argument("--agent1-interactive", action="store_true", help="Run Agent 1 interactively: ask for guidance, show JSON, wait for confirmation and allow refinement")
    args = parser.parse_args()

    # Resolve coordinates from place name if lat/lon not provided
    lat, lon, place_name = args.lat, args.lon, args.place
    if lat is None or lon is None:
        from tools.geocode import resolve_place_to_coordinates
        coords = resolve_place_to_coordinates(
            place_name or "São Paulo",
            use_llm_fallback=True,
            gemini_api_key=args.gemini_api_key,
        )
        if coords is None:
            print("Error: Could not resolve coordinates for place. Set --lat and --lon explicitly or use a different --place.")
            sys.exit(1)
        lat, lon, place_name = coords
        print(f"Place: {place_name} (lat {lat:.4f}, lon {lon:.4f})")

    if args.agent3_only:
        output_dir = Path(args.output_dir)
        evolution_path = output_dir / "visual_evolution.json"
        if not evolution_path.is_file():
            print(f"Error: {evolution_path} not found. Run the full pipeline first to create it.")
            sys.exit(1)
        with open(evolution_path, "r") as f:
            evolution = json.load(f)
        ref_path = evolution.get("reference_image_path")
        frames_dir = output_dir / "timelapse_frames"
        frame_paths = run_agent3(
            evolution_path,
            frames_dir,
            backend=args.agent3_backend,
            reference_image_path=ref_path,
            max_frames=args.agent3_max_frames,
        )
        result = {"frame_paths": [str(p) for p in frame_paths], "visual_evolution_path": str(evolution_path)}
    else:
        result = run_pipeline(
            species_id=args.species_id,
            species_name=args.species_name,
            lat=lat,
            lon=lon,
            place_name=place_name,
            simulation_years=args.years + 1,
            output_dir=args.output_dir,
            skip_agent3=args.skip_agent3,
            agent3_backend=args.agent3_backend,
            agent3_max_frames=args.agent3_max_frames,
            download_env_image=args.download_env_image,
            street_view_api_key=args.street_view_api_key,
            reference_image_path=args.reference_image,
            sources_dir=args.sources_dir,
            use_llm=not args.no_llm,
            gemini_api_key=args.gemini_api_key,
            agent1_interactive=args.agent1_interactive,
        )
    print("Pipeline complete.")
    for k, v in result.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
