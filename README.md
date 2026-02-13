# Living Tree — Multi-Agent Botanical Simulation

Four-agent system that turns scientific plant data and a geo-location into a **deterministic growth model**, a **time-series life simulation**, and **visual time-lapse prompts** (or generated images).

---

## Architecture

| Agent | Role | Input | Output |
|-------|------|--------|--------|
| **Orchestrator** | Middleman between user and pipeline | User input (interactive prompts) | Runs pipeline with collected parameters |
| **0. Academic Sources Agent** | Provide all data and info for Agent 1 | Data folder `academic_sources/` (PDF, TXT, optional `species_config.json`) | Single payload: documents, all_text, species_config, etc. |
| **1. Botanical Logic Architect** | Build biological growth model (plant as entity) | Agent 0 payload; uses **Gemini LLM** to interpret literature → structured JSON | **Growth Logic JSON** (deterministic Biological Engine) |
| **2. Environmental Simulator** | Predict plant life at a location; fetch Street View env image | Growth Logic + **place name** (coordinates looked up) or Lat/Lon + Weather API + optional Street View | **Visual Evolution JSON** (timestamp → health, visual description; includes reference_image_path when Street View is used) |
| **3. Visual Synthesis Agent** | Photorealistic botanical art | Visual Evolution JSON + optional reference image | **Per-frame images** via **Nano Banana** (Gemini) or prompts/other backends |

**LLM usage:** **Agent 1 uses Gemini** to interpret the literature provided by Agent 0 and output the Growth Logic JSON (plant as entity). Set `GEMINI_API_KEY` or pass `--gemini-api-key`. Use `--no-llm` to skip the LLM and use only `species_config.json` and defaults. Agent 3 image backends can call external APIs (e.g. DALL·E) but that is not an in-code LLM.

---

## Credentials you need (API keys)

Use **environment variables** or the CLI flags below. **Do not commit these keys** to git or share them in chat; keep them in a `.env` file or your shell profile.

| Purpose | Credential | Env variable | CLI fallback | Required? |
|--------|------------|--------------|--------------|-----------|
| **Agent 1 — LLM (Gemini)** to interpret literature and fill growth logic | Google AI (Gemini) API key | `GEMINI_API_KEY` | `--gemini-api-key` | Only if you use the LLM (omit `--no-llm`) and have literature in `academic_sources/` |
| **Agent 2 — Street View** environment image for the location | Google Maps/Street View API key | `GOOGLE_STREET_VIEW_API_KEY` | `--street-view-api-key` | Only if you use `--download-env-image` |
| **Agent 3 — image generation** (Nano Banana) | Gemini API key | `GEMINI_API_KEY` | — | When using default backend `nanobanana` (same key as Agent 1) |
| **Agent 3 — image generation** (DALL·E) | OpenAI API key | `OPENAI_API_KEY` | — | Only if you use `--agent3-backend openai` |

- **Gemini:** Get a key at [Google AI Studio](https://aistudio.google.com/apikey). Needed when Agent 1 uses the LLM to read your PDF/TXT and output the plant JSON.
- **Street View:** Enable “Street View Static API” (or Maps Static API) in [Google Cloud Console](https://console.cloud.google.com/apis/library). Needed only to fetch the environment photo for a location (after coordinates are resolved from the place name).
- **OpenAI:** Only if you want Agent 3 to generate images with DALL·E instead of writing prompt files.

**What to share with a collaborator or AI:** Share only the **names** of the env vars (e.g. “set `GEMINI_API_KEY`”) and where to get the keys; never paste the actual key values.

---

## JSON Schemas

- **Growth Logic** (`schemas/growth_logic_schema.json`): Environmental sensitivity (temp, humidity, soil pH, UV), growth phases (Seedling → Sapling → Mature → Decadence), dynamic variables (precipitation, solar radiation), visual morphology rules.
- **Visual Evolution** (`schemas/visual_evolution_schema.json`): Timeline of `{ timestamp, health_index, visual_description, environment_context }` for Agent 3.

---

## Agent 0: Academic Sources

**Agent 0** provides **all the data and info that Agent 1 needs**. It reads the **`academic_sources/`** data folder and returns a single payload: documents (with content), `all_text`, `species_config`, `data_path`, `source_names`, `has_literature`. Put in that folder:

- **PDF** and **.txt** files — papers, monographs, growth studies (TXT always read; PDF requires optional `pypdf`). Agent 1 can use the LLM (Gemini) to interpret this literature.
- **Optional: `species_config.json`** — pre-extracted parameters (you or another tool filled them from the literature). When present, Agent 1 uses this **first**; the LLM is then used only to **complete** fields you didn’t provide. So both approaches work together: species_config is primary, LLM fills the rest.

See **`academic_sources/README.md`** for the expected format of `species_config.json`. The pipeline uses this folder by default; override with `--sources-dir`.

---

## Quick Start

**Interactive mode (recommended):** Run `python main.py` with no arguments. The **Orchestrator** will ask for the species, **place name** (e.g. Paris, São Paulo), simulation years, and options for each agent. You don’t need to enter coordinates — the place is looked up automatically.

```bash
# From project root
python main.py
```

**CLI mode:** Pass arguments for non-interactive runs. You can pass **only the place name**; coordinates are resolved automatically via geocoding (Open-Meteo + optional Gemini fallback).

```bash
# Place name only — coordinates are looked up
python main.py --place "Paris" --years 20

# Or pass coordinates explicitly if you prefer
python main.py --lat -23.55 --lon -46.63 --place "São Paulo" --years 20
```

Outputs:

- `output/growth_logic.json` — Biological Engine (Agent 1)
- `output/visual_evolution.json` — Time-series with visual descriptions (Agent 2)
- `output/timelapse_frames/` — One image (e.g. PNG) or prompt file per frame (Agent 3, depending on backend)

---

## Running Agents Individually

**Agent 1 — Build Growth Logic (from Agent 0 data)**

```python
from agents.agent1_botanical_logic import build_growth_logic_from_sources, save_growth_logic

# Agent 0 data folder: TXT, PDF, optional species_config.json
logic = build_growth_logic_from_sources(
    "academic_sources",
    species_id="araucaria_001",
    species_name="Araucaria angustifolia",
)
save_growth_logic(logic, "output/growth_logic.json")
```

Or with explicit parameters (no database):

```python
from agents.agent1_botanical_logic import build_growth_logic, save_growth_logic
logic = build_growth_logic(
    species_id="araucaria_001",
    species_name="Araucaria angustifolia",
    temp_optimal=(15, 25),
    soil_preference="acidic",
)
save_growth_logic(logic, "output/growth_logic.json")
```

**Agent 2 — Simulate at a location**

When using the full pipeline (`main.py`), you only need to provide a **place name**; coordinates are resolved via `tools/geocode.py` (Open-Meteo Geocoding API, with optional Gemini fallback). To run Agent 2 standalone with explicit coordinates:

```bash
python agents/agent2_environmental_simulator.py -23.55 -46.63
# Or from Python:
# from agents.agent2_environmental_simulator import load_growth_logic, run_simulation, save_visual_evolution
# logic = load_growth_logic("output/growth_logic.json")
# evolution = run_simulation(logic, lat=-23.55, lon=-46.63, years=51, place_name="São Paulo")
# save_visual_evolution(evolution, "output/visual_evolution.json")
```

**Agent 3 — Generate frame prompts or images**

```python
from agents.agent3_visual_synthesis import run_agent3
run_agent3("output/visual_evolution.json", "output/timelapse_frames", backend="placeholder", max_frames=10)
# backend="openai" requires OPENAI_API_KEY and openai package
```

---

## Growth Logic JSON (Agent 1) — Recommended Shape

So that Agent 2 can **calculate** growth deterministically, Agent 1 produces a structure like:

```json
{
  "species_id": "araucaria_001",
  "species_name": "Araucaria angustifolia",
  "species_logic": {
    "growth_factors": {
      "temp_optimal": [18, 28],
      "temp_death_threshold": [-5, 45],
      "water_need_liters_per_month": "f(age) = 10 * log(age + 1)",
      "soil_preference": "acidic"
    },
    "dynamic_variables": {
      "precipitation_effect": "growth_mult = 0.5 + 0.5 * min(1, precip_mm / 150)",
      "solar_radiation_effect": "growth_mult *= min(1.2, 0.6 + radiation_kwh/5)"
    },
    "visual_rules": {
      "drought_response": "leaves turn brittle and yellow-brown",
      "high_uv_response": "smaller, thicker waxy leaves"
    }
  },
  "growth_phases": { "seedling": {...}, "sapling": {...}, "mature": {...}, "decadence": {...} },
  "visual_morphology": {
    "wind_high": "trunk diameter increases by 15%, height decreases"
  }
}
```

---

## Visual Evolution JSON (Agent 2) — Example Frame

```json
{
  "timestamp": "Year 5",
  "health_index": 0.85,
  "visual_description": "A 3-meter tall tree with a slender, silver-grey bark trunk. Leaves are vibrant emerald, clustered densely on the eastern side due to sunlight patterns. Small fractures in the bark suggest rapid growth during a wet spring.",
  "environment_context": "Deep red soil, mountainous backdrop."
}
```

---

## Reference Image — Background for Plant (Agent 2)

**Agent 2** accepts a reference image that defines the scene where the plant will be placed:

- **Your own image** (recommended): Place your background image in the `image/` folder, then pass `--reference-image filename.jpg` (e.g. `sao-paulo.jpg`). The plant will be added into this scene. The image is copied to `output/reference_image/`.
- **Street View** (alternative): Use `--download-env-image` to fetch a photo of the location from Google. Requires `GOOGLE_STREET_VIEW_API_KEY`.

If you provide a reference image, it overrides Street View. Agent 3 uses **image-to-image editing** for the first frame: it sends the reference image + a prompt to the Gemini API and receives the edited image directly (plant added in-place). Subsequent frames use frame chaining (evolve from the previous frame). Optionally set `GEMINI_FIRST_FRAME_MODEL=gemini-1.5-pro` to try that model for editing.

- **Module**: `tools/street_view.py`
- **API**: Google Street View Static API (metadata check + image download).
- **API key**: Set `GOOGLE_STREET_VIEW_API_KEY` or pass `--street-view-api-key`.

**Use from pipeline:**

```bash
# Place name only; coordinates are looked up, then Street View is fetched for that location
python main.py --place "São Paulo" --download-env-image --years 5 --agent3-max-frames 3

# Or with explicit coordinates
python main.py --lat -23.5505 --lon -46.6333 --place "São Paulo" --download-env-image --years 5 --agent3-max-frames 3
```

The image is saved under `output/reference_image/` (or `output/env_images/loc_{lat}_{lng}.jpg` when using Street View) and passed to Agent 3 as `reference_image_path`.

**Use standalone:**

```python
from tools.street_view import download_street_view

# Requires: pip install requests
path = download_street_view("YOUR_GOOGLE_API_KEY", -23.5505, -46.6333, folder="env_images")
# path is e.g. "env_images/loc_-23.5505_-46.6333.jpg" or None if no Street View
```

Or with env key:

```python
from tools.street_view import get_env_image_for_location
path = get_env_image_for_location(-23.5505, -46.6333, output_dir="output")
# Uses GOOGLE_STREET_VIEW_API_KEY; saves to output/env_images/
```

---

## Location / Geocoding

You don’t need to pass coordinates. Give a **place name** (e.g. `"Paris"`, `"São Paulo"`, `"Tokyo"`) and the pipeline resolves it to latitude/longitude:

- **Open-Meteo Geocoding API** (no API key) is used first.
- If no result is found, an **LLM fallback** (Gemini) can infer approximate coordinates when `GEMINI_API_KEY` is set.

- **Module:** `tools/geocode.py` — `geocode_place(place_name)`, `resolve_place_to_coordinates(place_name, use_llm_fallback=True)`.
- **Interactive mode:** Step 2 asks only for “Place name”; lat/lon are shown after lookup (or you can enter them manually if geocoding fails).
- **CLI:** Omit `--lat` and `--lon` and use `--place "City or region"`; coordinates are looked up before running Agent 2.

---

## Weather Data

Agent 2 uses **Open-Meteo** (no API key) for recent/historical data. For years outside the archive, the simulator uses a **synthetic climate** based on latitude and a simple yearly variation so the time-series remains deterministic.

---

## Agent 3 — Image Backends

- **nanobanana** (default): Uses **Nano Banana** (Gemini native image generation, model `gemini-2.5-flash-image`). Requires `google-genai` and `GEMINI_API_KEY` (same key as Agent 1). Generates one image per timeline frame. **First frame**: when a reference image is provided, uses **image-to-image editing** — sends the image + prompt to the API and receives the edited image directly. **Subsequent frames**: frame chaining (each frame evolves from the previous). Optionally stitches frames into an MP4 video (requires `pip install imageio[ffmpeg]`).
- **placeholder**: Writes the prompt and metadata to `.txt` and `.meta.json` per frame (no API key).
- **openai**: Uses DALL·E 3 (`openai` package + `OPENAI_API_KEY`) to generate images.
- **local**: Placeholder for Stable Diffusion or other local models; extend `_generate_local()` in `agent3_visual_synthesis.py`.

---

## Agent 1: species_config + Gemini

Agent 1 supports **both** inputs and uses them together:

- **species_config.json** — Pre-extracted parameters (you or another tool). When present, these values are **primary**; Agent 1 does not overwrite them with the LLM.
- **Gemini (LLM)** — Interprets the literature from Agent 0 and fills in **only the fields you didn’t provide** in species_config (environmental sensitivity, growth phases, visual rules, morphology). So the LLM **completes** the rest.

- **API key:** Set `GEMINI_API_KEY` or pass `--gemini-api-key`. Get a key at [Google AI Studio](https://aistudio.google.com/apikey).
- **Disable LLM:** Run with `--no-llm` to use only `species_config.json` and defaults (no Gemini call).
- **Dependency:** `google-generativeai` (see `requirements.txt`).

The Growth Logic JSON remains **deterministic** so Agent 2 can run a repeatable time-series simulation.

### Interactive mode: guidance and confirmation

Agent 1 can run **interactively** so you can:

1. **Give additional guidance at the start** — Before the LLM runs, you are asked: *"Any additional guidance for creating the plant entity JSON?"* Your answer is **appended to the main prompt** sent to the LLM (e.g. "Prefer conservative temperature ranges" or "Emphasize drought response").
2. **Confirm before finalizing** — After the JSON is generated, it is shown and you are asked: *"Is this correct? Type 'yes' to confirm, or type instructions to refine."*
3. **Refine with additional prompts** — If you type refinement instructions instead of "yes", they are sent to the LLM as a **follow-up**: the current JSON plus your instructions produce a revised JSON. This repeats until you type **yes**.

**How to run interactively:**

- **Pipeline:** `python main.py --agent1-interactive --place "São Paulo" ...` (or `--lat` / `--lon` if you prefer). Agent 1 runs interactively, then the pipeline continues with Agent 2 and 3 after you confirm.
- **Agent 1 only:** `python agents/agent1_botanical_logic.py --interactive --sources-dir academic_sources -o output/growth_logic.json`

In code you can pass **additional_guidance** into `build_growth_logic_from_sources(..., additional_guidance="...")` to append instructions to the main LLM prompt without using the interactive flow.
