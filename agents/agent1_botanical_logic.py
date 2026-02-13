"""
Agent 1: The Botanical Logic Architect

Extracts a "Biological Growth Model" from scientific studies into a structured,
deterministic Growth Logic JSON. Treats the plant as an entity and describes
how it reacts to any environmental input.

Input: Agent 0 payload (all data and info from academic_sources/). Agent 1 uses
       an LLM (Gemini) to understand the combined literature and output the
       plant's behavior as structured JSON.
Output: Growth Logic JSON conforming to schemas/growth_logic_schema.json
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from agents.agent0_academic_sources import (
    get_academic_database_path,
    load_documents,
    load_species_config,
    get_all_sources_text,
    SPECIES_CONFIG_FILENAME,
)

try:
    from google import genai as genai_client
    from google.genai import types as genai_types
    _GEMINI_AVAILABLE = True
except ImportError:
    genai_client = None  # type: ignore
    genai_types = None  # type: ignore
    _GEMINI_AVAILABLE = False

# Default path to schema for validation
SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schemas" / "growth_logic_schema.json"

# Default Agent 0 data path (academic_sources folder)
DEFAULT_ACADEMIC_SOURCES = Path(__file__).resolve().parent.parent / "academic_sources"

# System prompt for Gemini: plant as entity, output as Growth Logic JSON
_GEMINI_SYSTEM = """You are a Botanical Data Scientist. Your task is to read scientific literature about a plant species and output a single JSON object that describes THE PLANT AS AN ENTITY: its identity, environmental sensitivity, growth phases, and how it behaves and looks under different conditions.

Output a valid JSON object with exactly this structure (use the keys below; use arrays of two numbers for ranges in °C or units as stated):

- species_id: string (e.g. "araucaria_001")
- species_name: string (scientific or common name)
- species_logic: object with:
  - growth_factors: object with temp_optimal [min,max], temp_death_threshold [min,max], humidity_optimal [min,max], humidity_death_threshold [min,max], soil_ph_optimal [min,max], soil_ph_death_threshold [min,max], uv_index_optimal [min,max], uv_index_death_threshold [min,max] (all arrays of 2 numbers), water_need_liters_per_month as string like "f(age) = 10 * log(age + 1)", soil_preference one of "acidic"|"neutral"|"alkaline"|"variable", growth_rate_base number 0-1
  - dynamic_variables: object with precipitation_effect, solar_radiation_effect (strings describing how growth rate is affected)
  - visual_rules: object with string values for drought_response, high_uv_response, frost_response, waterlogging_response (how the plant looks under those conditions)
- growth_phases: object with keys seedling, sapling, mature, decadence; each value: { year_start, year_end, height_range_m [min,max], trunk_diameter_cm_range [min,max], description }
- visual_morphology: object with wind_high, wind_low, shade, full_sun (strings describing structural response)

Extract from the literature whatever is stated; for missing values use sensible defaults. Output ONLY the JSON object, no markdown code fence and no explanation."""


def build_growth_logic(
    species_id: str,
    species_name: str,
    *,
    temp_optimal: tuple[float, float] = (18, 28),
    temp_death: tuple[float, float] = (-5, 45),
    humidity_optimal: tuple[float, float] = (50, 85),
    humidity_death: tuple[float, float] = (10, 100),
    soil_ph_optimal: tuple[float, float] = (5.5, 6.5),
    soil_ph_death: tuple[float, float] = (4.0, 8.5),
    uv_optimal: tuple[float, float] = (3, 7),
    uv_death: tuple[float, float] = (0, 12),
    water_formula: str = "10 * log(age + 1)",
    soil_preference: str = "acidic",
    growth_rate_base: float = 0.7,
    precipitation_effect: str = "growth_mult = 0.5 + 0.5 * min(1, precip_mm / 150)",
    solar_radiation_effect: str = "growth_mult *= min(1.2, 0.6 + radiation_kwh/5)",
    visual_rules: dict[str, str] | None = None,
    growth_phases: dict[str, Any] | None = None,
    visual_morphology: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Build a deterministic Growth Logic JSON from structured parameters.
    Parameters can be filled from literature extraction (e.g. by an LLM reading studies).
    """
    default_visual_rules = {
        "drought_response": "leaves turn brittle and yellow-brown",
        "high_uv_response": "smaller, thicker waxy leaves",
        "frost_response": "leaf margins brown, defoliation",
        "waterlogging_response": "root rot, yellowing lower leaves",
    }
    default_phases = {
        "seedling": {"year_start": 0, "year_end": 3, "height_range_m": [0.1, 0.8], "trunk_diameter_cm_range": [0.5, 3], "description": "Early establishment"},
        "sapling": {"year_start": 3, "year_end": 12, "height_range_m": [0.8, 4], "trunk_diameter_cm_range": [3, 15], "description": "Rapid vertical growth"},
        "mature": {"year_start": 12, "year_end": 45, "height_range_m": [4, 12], "trunk_diameter_cm_range": [15, 45], "description": "Canopy development"},
        "decadence": {"year_start": 45, "year_end": 80, "height_range_m": [10, 12], "trunk_diameter_cm_range": [40, 55], "description": "Senescence, hollowing"},
    }
    default_morphology = {
        "wind_high": "trunk diameter increases by 15%, height decreases",
        "wind_low": "standard proportions",
        "shade": "elongated internodes, larger leaves",
        "full_sun": "denser canopy, thicker bark",
    }

    logic = {
        "species_id": species_id,
        "species_name": species_name,
        "species_logic": {
            "growth_factors": {
                "temp_optimal": list(temp_optimal),
                "temp_death_threshold": list(temp_death),
                "humidity_optimal": list(humidity_optimal),
                "humidity_death_threshold": list(humidity_death),
                "soil_ph_optimal": list(soil_ph_optimal),
                "soil_ph_death_threshold": list(soil_ph_death),
                "uv_index_optimal": list(uv_optimal),
                "uv_index_death_threshold": list(uv_death),
                "water_need_liters_per_month": f"f(age) = {water_formula}",
                "soil_preference": soil_preference,
                "growth_rate_base": growth_rate_base,
            },
            "dynamic_variables": {
                "precipitation_effect": precipitation_effect,
                "solar_radiation_effect": solar_radiation_effect,
            },
            "visual_rules": {**(default_visual_rules), **(visual_rules or {})},
        },
        "growth_phases": growth_phases or default_phases,
        "visual_morphology": {**(default_morphology), **(visual_morphology or {})},
    }
    return logic


def evaluate_water_need(age_years: float, formula: str) -> float:
    """
    Deterministic evaluation of water need from formula string.
    Supports expressions with 'age' and math (log, min, max).
    """
    safe_dict: dict[str, Any] = {"log": math.log, "min": min, "max": max, "age": age_years}
    try:
        # Extract expression after "f(age) = " if present
        expr = formula.replace("f(age) = ", "").strip()
        return float(eval(expr, {"__builtins__": {}}, safe_dict))
    except Exception:
        return 10.0 * math.log(age_years + 1)


def load_schema() -> dict[str, Any]:
    """Load JSON schema for optional validation."""
    with open(SCHEMA_PATH, "r") as f:
        return json.load(f)


def save_growth_logic(logic: dict[str, Any], path: str | Path) -> None:
    """Write Growth Logic JSON to file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(logic, f, indent=2)


def _config_to_build_args(config: dict[str, Any]) -> dict[str, Any]:
    """Convert species_config.json keys to build_growth_logic() keyword arguments."""
    args: dict[str, Any] = {}
    # Ranges: JSON arrays → tuples for build_growth_logic
    range_keys = (
        "temp_optimal", "temp_death", "humidity_optimal", "humidity_death",
        "soil_ph_optimal", "soil_ph_death", "uv_optimal", "uv_death",
    )
    for key in range_keys:
        if key in config and isinstance(config[key], list) and len(config[key]) >= 2:
            args[key] = (float(config[key][0]), float(config[key][1]))
    # Scalars and strings
    for key in ("water_formula", "soil_preference", "growth_rate_base",
                "precipitation_effect", "solar_radiation_effect"):
        if key in config and config[key] is not None:
            args[key] = config[key]
    if "growth_rate_base" in args and isinstance(args["growth_rate_base"], (int, float)):
        args["growth_rate_base"] = float(args["growth_rate_base"])
    # Nested dicts
    if "visual_rules" in config and isinstance(config["visual_rules"], dict):
        args["visual_rules"] = config["visual_rules"]
    if "growth_phases" in config and isinstance(config["growth_phases"], dict):
        args["growth_phases"] = config["growth_phases"]
    if "visual_morphology" in config and isinstance(config["visual_morphology"], dict):
        args["visual_morphology"] = config["visual_morphology"]
    return args


def _extract_json_from_response(text: str) -> dict[str, Any] | None:
    """Strip markdown code blocks and parse JSON from LLM response."""
    if not text or not text.strip():
        return None
    text = text.strip()
    # Remove ```json ... ``` or ``` ... ```
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _llm_response_to_build_args(parsed: dict[str, Any]) -> dict[str, Any]:
    """Convert Gemini's full growth-logic-shaped JSON into build_growth_logic() kwargs."""
    args: dict[str, Any] = {}
    args["species_id"] = parsed.get("species_id", "species_001")
    args["species_name"] = parsed.get("species_name", "Example Plant")
    sl = parsed.get("species_logic") or {}
    gf = sl.get("growth_factors") or {}
    for key, json_key in [
        ("temp_optimal", "temp_optimal"),
        ("temp_death", "temp_death_threshold"),
        ("humidity_optimal", "humidity_optimal"),
        ("humidity_death", "humidity_death_threshold"),
        ("soil_ph_optimal", "soil_ph_optimal"),
        ("soil_ph_death", "soil_ph_death_threshold"),
        ("uv_optimal", "uv_index_optimal"),
        ("uv_death", "uv_index_death_threshold"),
    ]:
        val = gf.get(json_key)
        if isinstance(val, list) and len(val) >= 2:
            args[key] = (float(val[0]), float(val[1]))
    if gf.get("water_need_liters_per_month"):
        w = str(gf["water_need_liters_per_month"]).replace("f(age) = ", "").strip()
        args["water_formula"] = w
    if gf.get("soil_preference") is not None:
        args["soil_preference"] = gf["soil_preference"]
    if gf.get("growth_rate_base") is not None:
        args["growth_rate_base"] = float(gf["growth_rate_base"])
    dv = sl.get("dynamic_variables") or {}
    if dv.get("precipitation_effect"):
        args["precipitation_effect"] = dv["precipitation_effect"]
    if dv.get("solar_radiation_effect"):
        args["solar_radiation_effect"] = dv["solar_radiation_effect"]
    if sl.get("visual_rules"):
        args["visual_rules"] = sl["visual_rules"]
    if parsed.get("growth_phases"):
        args["growth_phases"] = parsed["growth_phases"]
    if parsed.get("visual_morphology"):
        args["visual_morphology"] = parsed["visual_morphology"]
    return args


def _generate_growth_logic_from_llm(
    species_id: str,
    species_name: str,
    api_key: str | None = None,
    model: str = "gemini-2.0-flash",
    additional_guidance: str | None = None,
) -> dict[str, Any] | None:
    """
    Ask Gemini to generate Growth Logic JSON from its botanical knowledge of the species.
    No literature or files are used — only the species name. The LLM uses its knowledge
    to produce species-specific growth logic.
    Returns None if Gemini is unavailable or the response is invalid.
    """
    if not _GEMINI_AVAILABLE or not genai_client:
        return None
    key = (api_key or "").strip() or __import__("os").environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return None
    try:
        client = genai_client.Client(api_key=key)
        full_prompt = (
            _GEMINI_SYSTEM
            + "\n\n---\n\n"
            f"Generate the Growth Logic JSON for the plant species: {species_name} (id: {species_id}).\n\n"
            "Use your botanical knowledge about this species — its native habitat, typical temperature "
            "and soil preferences, growth habit, life cycle, and visual characteristics. "
            "Produce SPECIFIC parameters for this species, not generic defaults.\n\n"
        )
        if additional_guidance and additional_guidance.strip():
            full_prompt += (
                "Additional guidance from the user:\n"
                f"{additional_guidance.strip()}\n\n"
            )
        full_prompt += "Output the Growth Logic JSON for this plant entity (only the JSON object)."
        config = genai_types.GenerateContentConfig(temperature=0.3) if genai_types else None
        response = client.models.generate_content(
            model=model,
            contents=full_prompt,
            config=config,
        )
        text = getattr(response, "text", None)
        if not text and getattr(response, "candidates", None):
            cand = response.candidates[0]
            if hasattr(cand, "content") and cand.content and cand.content.parts:
                text = getattr(cand.content.parts[0], "text", None)
        if not text:
            return None
        parsed = _extract_json_from_response(text)
        if not parsed:
            return None
        return _llm_response_to_build_args(parsed)
    except Exception:
        return None


def _refine_growth_logic_with_gemini(
    current_logic: dict[str, Any],
    refinement_instruction: str,
    api_key: str | None = None,
    model: str = "gemini-2.0-flash",
) -> dict[str, Any] | None:
    """
    Ask Gemini to revise the Growth Logic JSON according to user feedback.
    Returns updated build_growth_logic kwargs or None.
    """
    if not _GEMINI_AVAILABLE or not genai_client:
        return None
    key = (api_key or "").strip() or __import__("os").environ.get("GEMINI_API_KEY", "").strip()
    if not key or not refinement_instruction.strip():
        return None
    # Strip internal keys for the prompt
    logic_for_llm = {k: v for k, v in current_logic.items() if not k.startswith("_")}
    try:
        client = genai_client.Client(api_key=key)
        prompt = (
            "You are a Botanical Data Scientist. Below is the current Growth Logic JSON for a plant entity. "
            "The user requested changes. Output the complete revised Growth Logic JSON (same structure, valid JSON only, no markdown).\n\n"
            f"Current JSON:\n{json.dumps(logic_for_llm, indent=2)}\n\n"
            f"User requested changes:\n{refinement_instruction.strip()}\n\n"
            "Output the revised Growth Logic JSON (only the JSON object)."
        )
        config = genai_types.GenerateContentConfig(temperature=0.2) if genai_types else None
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )
        text = getattr(response, "text", None)
        if not text and getattr(response, "candidates", None):
            cand = response.candidates[0]
            if hasattr(cand, "content") and cand.content and cand.content.parts:
                text = getattr(cand.content.parts[0], "text", None)
        if not text:
            return None
        parsed = _extract_json_from_response(text)
        if not parsed:
            return None
        return _llm_response_to_build_args(parsed)
    except Exception:
        return None


def build_growth_logic_from_sources(
    sources_dir: str | Path | None = None,
    species_id: str = "species_001",
    species_name: str = "Example Plant",
    use_llm: bool = True,
    gemini_api_key: str | None = None,
    additional_guidance: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """
    Build Growth Logic JSON by asking the LLM to generate it from its botanical knowledge.

    No files or literature are used. The LLM receives only the species name and produces
    species-specific growth logic (temp ranges, phases, visual rules, etc.).
    additional_guidance: optional user instructions appended to the prompt.
    kwargs: override any field after LLM generation.
    """
    build_kwargs: dict[str, Any] = {"species_id": species_id, "species_name": species_name}

    if use_llm and _GEMINI_AVAILABLE:
        llm_args = _generate_growth_logic_from_llm(
            species_id=species_id,
            species_name=species_name,
            api_key=gemini_api_key,
            additional_guidance=additional_guidance,
        )
        if llm_args:
            build_kwargs.update(llm_args)
            build_kwargs["_llm_used"] = True

    build_kwargs.update(kwargs)
    _llm_used = build_kwargs.pop("_llm_used", False)

    logic = build_growth_logic(**{k: v for k, v in build_kwargs.items() if not k.startswith("_")})
    logic["_sources_consulted"] = []
    if _llm_used:
        logic["_llm_used"] = "gemini"
    return logic


def run_agent1_interactive(
    sources_dir: str | Path | None = None,
    species_id: str = "species_001",
    species_name: str = "Example Plant",
    use_llm: bool = True,
    gemini_api_key: str | None = None,
    output_path: str | Path | None = None,
    max_refinement_rounds: int = 10,
) -> dict[str, Any]:
    """
    Run Agent 1 with interactive prompts: ask for additional guidance at the start,
    generate the plant entity JSON, then wait for user confirmation. If the user
    provides refinement instructions, append them to the prompt and re-run the LLM
    until the user confirms.

    - Asks: "Any additional guidance for creating the plant entity JSON? (Enter to skip)"
    - Generates initial JSON (with that guidance in the main LLM prompt).
    - Shows the JSON and asks: "Is this correct? Type 'yes' to confirm, or type instructions to refine."
    - If the user types refinement text: calls the LLM again with current JSON + instructions,
      updates the logic, and repeats. Additional prompt is used to revise the JSON.
    - When the user types 'yes', finalizes and saves to output_path (if given), then returns the logic.
    """
    output_path = Path(output_path) if output_path else None
    payload = {"source_names": [], "species_config": None}  # No file sources — LLM only

    # 1. Ask for additional guidance at the beginning
    print("Agent 1 (Botanical Logic Architect) — Interactive mode")
    print("-" * 50)
    guidance_input = input(
        "Any additional guidance for creating the plant entity JSON?\n"
        "(e.g. 'Prefer conservative temperature ranges' or 'Emphasize drought response' — or press Enter to skip): "
    ).strip()
    additional_guidance = guidance_input if guidance_input else None

    # 2. Generate initial logic
    logic = build_growth_logic_from_sources(
        species_id=species_id,
        species_name=species_name,
        use_llm=use_llm,
        gemini_api_key=gemini_api_key,
        additional_guidance=additional_guidance,
    )
    build_kwargs: dict[str, Any] = {
        "species_id": logic.get("species_id", species_id),
        "species_name": logic.get("species_name", species_name),
    }
    config = payload.get("species_config")
    config_args = _config_to_build_args(config) if config else {}
    # Rebuild build_kwargs from current logic so we can merge refinements
    def _logic_to_build_args(l: dict[str, Any]) -> dict[str, Any]:
        out = {"species_id": l.get("species_id"), "species_name": l.get("species_name")}
        sl = l.get("species_logic") or {}
        gf = sl.get("growth_factors") or {}
        for key, jk in [
            ("temp_optimal", "temp_optimal"), ("temp_death", "temp_death_threshold"),
            ("humidity_optimal", "humidity_optimal"), ("humidity_death", "humidity_death_threshold"),
            ("soil_ph_optimal", "soil_ph_optimal"), ("soil_ph_death", "soil_ph_death_threshold"),
            ("uv_optimal", "uv_index_optimal"), ("uv_death", "uv_index_death_threshold"),
        ]:
            if isinstance(gf.get(jk), list) and len(gf[jk]) >= 2:
                out[key] = (float(gf[jk][0]), float(gf[jk][1]))
        if gf.get("water_need_liters_per_month"):
            out["water_formula"] = str(gf["water_need_liters_per_month"]).replace("f(age) = ", "").strip()
        for k in ("soil_preference", "growth_rate_base"):
            if gf.get(k) is not None:
                out[k] = gf[k]
        dv = sl.get("dynamic_variables") or {}
        if dv.get("precipitation_effect"): out["precipitation_effect"] = dv["precipitation_effect"]
        if dv.get("solar_radiation_effect"): out["solar_radiation_effect"] = dv["solar_radiation_effect"]
        if sl.get("visual_rules"): out["visual_rules"] = sl["visual_rules"]
        if l.get("growth_phases"): out["growth_phases"] = l["growth_phases"]
        if l.get("visual_morphology"): out["visual_morphology"] = l["visual_morphology"]
        return out
    build_kwargs = _logic_to_build_args(logic)

    # 3. Confirmation loop with optional refinement
    rounds = 0
    while rounds <= max_refinement_rounds:
        print("\n--- Generated Growth Logic JSON ---")
        print(json.dumps({k: v for k, v in logic.items() if not k.startswith("_")}, indent=2))
        print("-" * 50)
        confirm = input(
            "Is this correct? Type 'yes' to confirm and finalize, or type instructions to refine the JSON: "
        ).strip()
        if confirm.lower() in ("yes", "y"):
            break
        if not confirm:
            print("Please type 'yes' to confirm or provide refinement instructions.")
            rounds += 1
            continue
        # Refinement: call LLM with current logic + user instruction
        refinement_args = _refine_growth_logic_with_gemini(
            logic, confirm, api_key=gemini_api_key
        )
        if not refinement_args:
            print("Refinement failed (LLM unavailable or invalid response). Try again or type 'yes' to keep current.")
            rounds += 1
            continue
        build_kwargs.update(refinement_args)
        logic = build_growth_logic(**build_kwargs)
        logic["_sources_consulted"] = payload.get("source_names", [])
        if config:
            logic["_config_source"] = SPECIES_CONFIG_FILENAME
        logic["_llm_used"] = "gemini"
        rounds += 1

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_growth_logic(logic, output_path)
        print(f"\nSaved to {output_path}")
    print("Agent 1 finalized.")
    return logic


def run_agent1_from_studies(
    study_sources: list[str] | None = None,
    species_id: str = "species_001",
    species_name: str = "Example Plant",
    sources_dir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Run Agent 1 from the academic database (or explicit list of paths).

    If study_sources is given, only those paths are considered (and must be
    under the project). If not given, sources_dir (default: Agent 0 data folder)
    is used and Agent 0 is consulted.
    """
    if study_sources:
        # Legacy: explicit list of paths; still use config from default DB if present
        config = load_species_config(sources_dir or DEFAULT_ACADEMIC_SOURCES)
        build_kwargs = _config_to_build_args(config) if config else {}
        logic = build_growth_logic(species_id=species_id, species_name=species_name, **build_kwargs)
        logic["_sources_consulted"] = [Path(p).name for p in study_sources]
        return logic
    return build_growth_logic_from_sources(
        sources_dir=sources_dir or DEFAULT_ACADEMIC_SOURCES,
        species_id=species_id,
        species_name=species_name,
    )


if __name__ == "__main__":
    import argparse
    _root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Agent 1: Botanical Logic Architect")
    parser.add_argument("--interactive", action="store_true", help="Ask for guidance, show JSON, wait for confirmation and allow refinement")
    parser.add_argument("--sources-dir", default=None, help="Agent 0 data folder (default: academic_sources)")
    parser.add_argument("--output", "-o", default=None, help="Output JSON path (default: output/growth_logic.json in interactive)")
    parser.add_argument("--species-id", default="species_001")
    parser.add_argument("--species-name", default="Example Plant")
    parser.add_argument("--no-llm", action="store_true", help="Disable Gemini")
    args = parser.parse_args()
    if args.interactive:
        out = Path(args.output) if args.output else _root / "output" / "growth_logic.json"
        run_agent1_interactive(
            sources_dir=args.sources_dir or _root / "academic_sources",
            species_id=args.species_id,
            species_name=args.species_name,
            use_llm=not args.no_llm,
            output_path=out,
        )
    else:
        logic = build_growth_logic(
            species_id="araucaria_001",
            species_name="Araucaria angustifolia",
            temp_optimal=(15, 25),
            soil_preference="acidic",
        )
        out = _root / "output" / "growth_logic_example.json"
        save_growth_logic(logic, out)
        print("Saved:", out)
