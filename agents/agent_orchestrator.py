"""
Orchestrator Agent — Middleman between the user and the Living Tree pipeline.

Executes as it goes: asks only what's needed for each step, runs that step immediately,
then moves to the next. No upfront planning or summary.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

# Default paths
DEFAULT_SOURCES_DIR = Path(__file__).resolve().parent.parent / "academic_sources"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"


def _prompt(
    message: str,
    default: str | None = None,
    validator: Callable[[str], bool] | None = None,
) -> str:
    """Prompt user for input. Returns trimmed string or default if empty."""
    if default is not None:
        prompt = f"{message} [{default}]: "
    else:
        prompt = f"{message}: "
    while True:
        value = input(prompt).strip()
        if not value and default is not None:
            return default
        if not value:
            print("  (please enter a value)")
            continue
        if validator and not validator(value):
            print("  (invalid value, try again)")
            continue
        return value


def _prompt_yes_no(message: str, default: bool = True) -> bool:
    """Prompt for yes/no. Default when user presses Enter."""
    suffix = " [Y/n]" if default else " [y/N]"
    while True:
        value = input(f"{message}{suffix}: ").strip().lower()
        if not value:
            return default
        if value in ("y", "yes"):
            return True
        if value in ("n", "no"):
            return False
        print("  (enter y or n)")


def _prompt_number(
    message: str,
    default: int | float,
    min_val: float | None = None,
    max_val: float | None = None,
    as_int: bool = True,
) -> int | float:
    """Prompt for a number. Returns default if empty."""
    default_str = str(int(default) if as_int and isinstance(default, (int, float)) else default)
    while True:
        value = input(f"{message} [{default_str}]: ").strip()
        if not value:
            return default
        try:
            num = int(value) if as_int else float(value)
            if min_val is not None and num < min_val:
                print(f"  (must be >= {min_val})")
                continue
            if max_val is not None and num > max_val:
                print(f"  (must be <= {max_val})")
                continue
            return num
        except ValueError:
            print("  (enter a valid number)")


def run_orchestrator(run_pipeline_fn) -> dict:
    """
    Interactive orchestrator: executes as it goes. Asks only what's needed
    for each step, runs that step, shows the result, then continues.
    """
    from agents.agent1_botanical_logic import (
        build_growth_logic_from_sources,
        run_agent1_interactive,
        save_growth_logic,
    )
    from agents.agent2_environmental_simulator import (
        load_growth_logic,
        run_simulation,
        save_visual_evolution,
    )
    from agents.agent3_visual_synthesis import run_agent3

    print()
    print("=" * 60)
    print("  Living Tree — Botanical Simulation")
    print("  I'll ask for what I need at each step and run it immediately.")
    print("=" * 60)
    print()

    output_dir = Path(DEFAULT_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    logic_path = output_dir / "growth_logic.json"
    evolution_path = output_dir / "visual_evolution.json"
    reference_image_path = None

    # ─── Step 1: Agent 1 (Growth Logic) ───────────────────────────────────────
    print("─── Step 1: Growth Logic (Agent 1) ───")
    print("  Agent 1 uses the LLM to generate growth logic from its botanical knowledge.")
    species_name = _prompt("Plant species name (e.g. Araucaria angustifolia)", "Example Plant")
    species_id = species_name.lower().replace(" ", "_").replace("-", "_")
    if not species_id.replace("_", "").isalnum():
        species_id = "species_001"
    agent1_interactive = _prompt_yes_no("Run interactively (refine JSON before continuing)?", default=False)

    print("\n  Running Agent 1...")
    if agent1_interactive:
        run_agent1_interactive(
            sources_dir=None,
            species_id=species_id,
            species_name=species_name,
            use_llm=True,
            gemini_api_key=None,
            output_path=logic_path,
        )
    else:
        growth_logic = build_growth_logic_from_sources(
            species_id=species_id,
            species_name=species_name,
            use_llm=True,
            gemini_api_key=None,
        )
        save_growth_logic(growth_logic, logic_path)

    growth_logic = load_growth_logic(logic_path)
    print(f"  ✓ Saved: {logic_path}")
    print()

    # ─── Step 2: Agent 2 (Visual Evolution) ────────────────────────────────────
    print("─── Step 2: Environmental Simulation (Agent 2) ───")
    place_name = _prompt("Place name (e.g. Paris, São Paulo, Tokyo)", "São Paulo")
    from tools.geocode import resolve_place_to_coordinates
    coords = resolve_place_to_coordinates(place_name, use_llm_fallback=True)
    if coords is None:
        print("  Could not find coordinates for that place. Enter them manually:")
        lat = _prompt_number("Latitude", -23.55, -90, 90, as_int=False)
        lon = _prompt_number("Longitude", -46.63, -180, 180, as_int=False)
        place_display = place_name
    else:
        lat, lon, place_display = coords
        print(f"  → Using {place_display} (lat {lat:.4f}, lon {lon:.4f})")
    years = _prompt_number("Simulation years", 21, min_val=1, max_val=500)
    print("  Reference image: filename in the image/ folder — the plant will be added to it.")
    ref_image = _prompt("Image filename in image/ (e.g. sao-paulo.jpg, or Enter to skip)", "")
    reference_image_path = ref_image.strip() or None
    download_env_image = False
    if not reference_image_path:
        download_env_image = _prompt_yes_no("Download Street View environment image instead?", default=False)

    print("\n  Running Agent 2...")
    evolution = run_simulation(
        growth_logic,
        lat=float(lat),
        lon=float(lon),
        years=int(years) + 1,
        place_name=place_display,
        download_env_image=download_env_image,
        street_view_api_key=None,
        reference_image_path=reference_image_path,
        output_dir=output_dir,
    )
    save_visual_evolution(evolution, evolution_path)
    reference_image_path = evolution.get("reference_image_path")
    print(f"  ✓ Saved: {evolution_path} ({len(evolution.get('timeline', []))} frames)")
    if reference_image_path:
        print(f"  ✓ Reference image: {reference_image_path}")
    print()

    # ─── Step 3: Agent 3 (Visual Synthesis) ────────────────────────────────────
    print("─── Step 3: Visual Synthesis (Agent 3) ───")
    run_agent3_step = _prompt_yes_no("Generate time-lapse frames (images or prompts)?", default=True)

    result = {
        "growth_logic_path": str(logic_path),
        "visual_evolution_path": str(evolution_path),
        "timeline_frames": len(evolution.get("timeline", [])),
    }
    if reference_image_path:
        result["env_image_path"] = reference_image_path

    if run_agent3_step:
        print("  Backends: nanobanana (Gemini images), placeholder (prompts only), openai, local")
        backend_input = _prompt("Image backend (nanobanana = generate PNG images)", "nanobanana", validator=lambda s: s.lower() in ("nanobanana", "placeholder", "openai", "local"))
        agent3_backend = backend_input.lower()
        agent3_max_frames = None
        if agent3_backend != "placeholder":
            limit = _prompt("Limit frames (Enter = no limit)", "")
            agent3_max_frames = int(limit) if limit.isdigit() else None

        print("\n  Running Agent 3...")
        frames_dir = output_dir / "timelapse_frames"
        frame_paths = run_agent3(
            evolution_path,
            frames_dir,
            backend=agent3_backend,
            reference_image_path=reference_image_path,
            max_frames=agent3_max_frames,
        )
        result["frame_paths"] = [str(p) for p in frame_paths]
        print(f"  ✓ Saved {len(frame_paths)} frames to {frames_dir}/")
    print()

    print("✓ Done.")
    for k, v in result.items():
        print(f"  {k}: {v}")
    print()

    return result
