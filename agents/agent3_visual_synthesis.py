"""
Agent 3: The Visual Synthesis Agent

Generative Artist for Photorealistic Botanical Visualization.
Takes the Visual Evolution JSON (from Agent 2) and a reference environment,
and produces one image per timestamp that integrates the plant into the location.

Technical directives:
- Consistency: trunk and branch patterns evolve logically frame-to-frame.
- Environmental lighting: match geo-location atmosphere (e.g. golden hour vs overcast).
- Botanical accuracy: leaf shape, flowering patterns from JSON visible.

Image generation: Nano Banana (Gemini) by default; optional OpenAI DALL·E or local.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# Nano Banana (Gemini native image generation) uses google-genai
try:
    from google import genai
    from google.genai import types as genai_types
    _NANOBANANA_AVAILABLE = True
except ImportError:
    genai = None  # type: ignore
    genai_types = None  # type: ignore
    _NANOBANANA_AVAILABLE = False


def build_image_prompt(
    frame: dict[str, Any],
    location_description: str,
    species_name: str,
    style: str = "photorealistic, botanical accuracy, natural lighting",
    *,
    is_evolution_from_previous: bool = False,
    previous_timestamp: str | None = None,
    add_tree_to_reference: bool = False,
    plant_only_for_compositing: bool = False,
    scene_context: dict[str, Any] | None = None,
) -> str:
    """
    Build a prompt for image generation from one timeline frame.
    - is_evolution_from_previous: evolve the plant in the reference image (next frame).
    - add_tree_to_reference: add the plant into the provided scene/background image.
    - plant_only_for_compositing: generate isolated plant on neutral bg for later compositing.
    - scene_context: dict with lighting, placement, integration from reference (for plant_only_for_compositing).
    """
    ts = frame.get("timestamp", "Year 0")
    desc = frame.get("visual_description", "")
    env = frame.get("environment_context", "")
    health = frame.get("health_index", 1.0)
    phase = frame.get("phase", "mature")

    setting = location_description or env
    if location_description and env and location_description != env:
        setting = f"{location_description}. {env}"

    if is_evolution_from_previous and previous_timestamp:
        # Evolution prompt: modify the previous frame to show growth
        prompt = (
            f"Evolve this plant to show one year of growth. "
            f"The image shows the plant at {previous_timestamp}. "
            f"Update it to show the plant at {ts}: {desc} "
            f"Keep the exact same scene, camera angle, lighting, background, and composition. "
            f"Only the plant changes — it should appear slightly taller and more developed. "
            f"Life stage: {phase}. Plant health: {health*100:.0f}%. "
            f"Style: {style}. Single coherent scene, no text or labels."
        )
    elif plant_only_for_compositing:
        # Isolated plant for compositing: match placement, integration, lighting from reference
        prompt = (
            f"Photorealistic {species_name} plant, isolated on plain white or light grey background. "
            f"At {ts}: {desc} Life stage: {phase}. Plant health: {health*100:.0f}%. "
            f"Single plant only, centered, full view. "
        )
        if scene_context and isinstance(scene_context, dict):
            lighting = scene_context.get("lighting", "").strip()
            placement = scene_context.get("placement", "").strip()
            integration = scene_context.get("integration", "").strip()
            parts = []
            if placement:
                parts.append(f"Placement context: {placement}")
            if integration:
                parts.append(f"Integration: {integration}")
            if lighting:
                parts.append(f"Lighting and atmosphere: {lighting}")
            if parts:
                prompt += (
                    "The plant will be composited into a scene. "
                    + ". ".join(parts) + ". "
                    "Render the plant as if photographed in that context. "
                )
        prompt += f"{style}. No text, no labels, no other objects."
    elif add_tree_to_reference:
        # Semantic masking / retouching (Gemini docs): add only the plant, keep everything else
        # https://ai.google.dev/gemini-api/docs/image-generation
        prompt = (
            f"Using the provided image, add only a {species_name} plant to the scene. "
            f"Keep everything else in the image exactly the same — the buildings, sky, ground, "
            f"pavement, walls, lighting, perspective, and composition. Do not alter any existing "
            f"element. Only add the plant in a natural placement (e.g. on the ground, by a path, "
            f"in a planter) so it appears as if it was part of the original photograph. "
            f"At {ts}: {desc} Life stage: {phase}. Plant health: {health*100:.0f}%. "
            f"Match the lighting, shadows, and atmosphere of the scene. "
            f"{style}. No text or labels."
        )
    else:
        # Initial frame: create from scratch
        prompt = (
            f"Photorealistic image of a {species_name} plant at {ts}. "
            f"{desc} "
            f"Setting: {setting}. "
            f"Life stage: {phase}. Plant health: {health*100:.0f}%. "
            f"Style: {style}. Single coherent scene, no text or labels."
        )
    return prompt.strip()


def generate_image_for_frame(
    frame: dict[str, Any],
    evolution: dict[str, Any],
    output_path: Path,
    *,
    backend: str = "nanobanana",
    reference_image_path: str | Path | None = None,
    previous_frame_path: str | Path | None = None,
    previous_timestamp: str | None = None,
) -> Path:
    """
    Generate one image for the given frame and save to output_path.

    backend: "nanobanana" (Gemini Nano Banana, default), "placeholder" (prompt only),
             "openai" (DALL·E), or "local" (Stable Diffusion / custom script).
    reference_image_path: optional reference for environment/lighting (first frame only).
    previous_frame_path: path to previous frame for consistency (evolve from it).
    previous_timestamp: timestamp string of previous frame for the prompt.
    """
    species_name = evolution.get("species_id", "plant").replace("_", " ").title()
    loc_desc = evolution.get("environment_context", "")

    # Use previous frame for evolution (consistency); else use env/user reference for first frame
    is_evolution = previous_frame_path is not None and Path(previous_frame_path).is_file()
    ref_for_generation = previous_frame_path if is_evolution else reference_image_path
    add_tree_to_ref = (
        not is_evolution
        and reference_image_path is not None
        and Path(reference_image_path).is_file()
    )

    prompt = build_image_prompt(
        frame,
        location_description=loc_desc,
        species_name=species_name,
        is_evolution_from_previous=is_evolution,
        previous_timestamp=previous_timestamp,
        add_tree_to_reference=add_tree_to_ref,
    )

    if backend == "placeholder":
        # No API key required: write prompt and metadata for later use
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "timestamp": frame.get("timestamp"),
            "prompt": prompt,
            "health_index": frame.get("health_index"),
            "phase": frame.get("phase"),
        }
        out.with_suffix(".txt").write_text(prompt, encoding="utf-8")
        out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out.with_suffix(".txt")

    if backend == "nanobanana":
        if add_tree_to_ref and reference_image_path and Path(reference_image_path).is_file():
            # First frame: image-to-image edit — send reference + prompt, get edited image back
            return _generate_image_to_image_edit(
                Path(reference_image_path), prompt, output_path,
            )
        return _generate_nanobanana(
            prompt,
            output_path,
            ref_for_generation,
            use_inpainting_mode=False,
        )

    if backend == "openai":
        if add_tree_to_ref and reference_image_path and Path(reference_image_path).is_file():
            # OpenAI DALL·E has no native image-to-image; fall back to compositing
            return _generate_with_compositing(
                frame, evolution, output_path,
                Path(reference_image_path), backend,
            )
        return _generate_openai(prompt, output_path, reference_image_path)

    if backend == "local":
        return _generate_local(prompt, output_path, reference_image_path)

    return Path(output_path)


def _aspect_ratio_from_image(img) -> str | None:
    """Return closest standard aspect ratio for ImageConfig. Valid: 1:1, 2:3, 3:2, 3:4, 4:3, 4:5, 5:4, 9:16, 16:9, 21:9."""
    w, h = img.size
    if w <= 0 or h <= 0:
        return None
    r = w / h
    ratios = [
        ("1:1", 1.0),
        ("4:3", 4 / 3),
        ("3:4", 3 / 4),
        ("16:9", 16 / 9),
        ("9:16", 9 / 16),
        ("3:2", 3 / 2),
        ("2:3", 2 / 3),
        ("21:9", 21 / 9),
        ("4:5", 4 / 5),
        ("5:4", 5 / 4),
    ]
    best_label, _ = min(ratios, key=lambda x: abs(x[1] - r))
    return best_label


def _generate_nanobanana(
    prompt: str,
    output_path: Path,
    reference_image_path: str | Path | None,
    use_inpainting_mode: bool = False,
) -> Path:
    """
    Generate image using Nano Banana (Gemini native image generation).
    - Default: gemini-2.5-flash-image (fast).
    - use_inpainting_mode: use gemini-3-pro-image-preview + ImageConfig for semantic
      masking / retouching when adding plant to a background (better preservation).
    See: https://ai.google.dev/gemini-api/docs/image-generation
    """
    if not _NANOBANANA_AVAILABLE or genai is None:
        raise RuntimeError(
            "Nano Banana backend requires: pip install google-genai. "
            "Then set GEMINI_API_KEY."
        )
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Nano Banana requires GEMINI_API_KEY to be set.")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        client = genai.Client(api_key=api_key)
        # Semantic masking: image first, then edit instruction (Gemini docs)
        contents = [prompt]
        ref_img = None
        if reference_image_path and Path(reference_image_path).is_file():
            try:
                from PIL import Image
                ref_img = Image.open(reference_image_path).convert("RGB")
                contents = [ref_img, prompt]
            except Exception:
                pass

        model = "gemini-3-pro-image-preview" if use_inpainting_mode else "gemini-2.5-flash-image"
        config_kwargs: dict = {"response_modalities": ["IMAGE"]}
        if use_inpainting_mode and ref_img is not None and genai_types:
            ar = _aspect_ratio_from_image(ref_img)
            if ar:
                config_kwargs["image_config"] = genai_types.ImageConfig(aspect_ratio=ar)

        config = genai_types.GenerateContentConfig(**config_kwargs) if genai_types else None
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )
        parts = getattr(response, "parts", None)
        if not parts and getattr(response, "candidates", None):
            parts = response.candidates[0].content.parts
        for part in parts or []:
            if getattr(part, "inline_data", None) is not None:
                if hasattr(part, "as_image"):
                    img = part.as_image()
                    if img is not None:
                        img.save(str(output_path))
                        return output_path
                import base64
                idata = part.inline_data
                data = getattr(idata, "data", None) or getattr(idata, "data_bytes", None)
                if data is not None:
                    raw = data if isinstance(data, bytes) else base64.b64decode(data)
                    output_path.write_bytes(raw)
                    return output_path
        raise RuntimeError("Nano Banana returned no image in the response.")
    except Exception as e:
        raise RuntimeError(f"Nano Banana image generation failed: {e}") from e


# Model for first-frame image-to-image edit (reference + prompt → edited image)
# Override with env GEMINI_FIRST_FRAME_MODEL (e.g. gemini-1.5-pro)
FIRST_FRAME_EDIT_MODEL = os.environ.get("GEMINI_FIRST_FRAME_MODEL", "gemini-2.5-flash-image")


def _generate_image_to_image_edit(
    reference_image_path: Path,
    prompt: str,
    output_path: Path,
) -> Path:
    """
    Image-to-image edit: send reference image + text prompt, get edited image back.
    Used for the first frame when a reference image exists. The model edits the
    image in-place (adds the plant) and returns the result.
    Structure: contents=[text, image], response_modalities=["IMAGE"].
    """
    if not _NANOBANANA_AVAILABLE or genai is None or genai_types is None:
        raise RuntimeError("Image-to-image edit requires: pip install google-genai. Set GEMINI_API_KEY.")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY required for image-to-image edit.")
    path = Path(reference_image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Reference image not found: {reference_image_path}")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "rb") as f:
            img_bytes = f.read()
        mime = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        client = genai.Client(api_key=api_key)
        img_part = genai_types.Part.from_bytes(data=img_bytes, mime_type=mime)
        contents = [prompt, img_part]
        config = genai_types.GenerateContentConfig(response_modalities=["IMAGE"])
        response = client.models.generate_content(
            model=FIRST_FRAME_EDIT_MODEL,
            contents=contents,
            config=config,
        )
        parts = getattr(response, "parts", None)
        if not parts and getattr(response, "candidates", None):
            parts = response.candidates[0].content.parts
        for part in parts or []:
            if getattr(part, "inline_data", None) is not None:
                if hasattr(part, "as_image"):
                    img = part.as_image()
                    if img is not None:
                        img.save(str(output_path))
                        return output_path
                import base64
                idata = part.inline_data
                data = getattr(idata, "data", None) or getattr(idata, "data_bytes", None)
                if data is not None:
                    raw = data if isinstance(data, bytes) else base64.b64decode(data)
                    output_path.write_bytes(raw)
                    return output_path
        raise RuntimeError("API returned no image in the response.")
    except Exception as e:
        raise RuntimeError(f"Image-to-image edit failed: {e}") from e


def _analyze_scene_from_image(reference_image_path: Path) -> dict[str, Any]:
    """
    Use Gemini vision to analyze the reference image for plant integration.
    Returns a dict with: lighting, placement, integration, position.
    position is one of: bottom_left, bottom_center, bottom_right.
    Returns empty dict on failure.
    """
    default: dict[str, Any] = {
        "lighting": "",
        "placement": "bottom of frame, near foreground",
        "integration": "match lighting and atmosphere",
        "position": "bottom_center",
    }
    if not _NANOBANANA_AVAILABLE or genai is None or genai_types is None:
        return default
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return default
    path = Path(reference_image_path)
    if not path.is_file():
        return default
    try:
        with open(path, "rb") as f:
            img_bytes = f.read()
        mime = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        client = genai.Client(api_key=api_key)
        img_part = genai_types.Part.from_bytes(data=img_bytes, mime_type=mime)
        prompt = (
            "You are analyzing a photo where a small plant will be composited. Output exactly "
            "4 lines in this format (one per line, no extra text):\n"
            "LIGHTING: [one sentence: type of light, color tone, camera angle]\n"
            "PLACEMENT: [where to put the plant, e.g. corner near railing, pavement crack, "
            "planter by wall, base of lamppost]\n"
            "INTEGRATION: [how it should look integrated: weathering, film grain, roots visible, "
            "dust, shadow, etc.]\n"
            "POSITION: [exactly one of: bottom_left, bottom_center, bottom_right]\n"
            "Be specific about the scene. Choose POSITION based on where the best spot is "
            "(left/center/right of frame)."
        )
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[img_part, prompt],
            config=genai_types.GenerateContentConfig(temperature=0.2),
        )
        text = getattr(response, "text", None)
        if not text and getattr(response, "candidates", None):
            cand = response.candidates[0]
            if hasattr(cand, "content") and cand.content and cand.content.parts:
                text = getattr(cand.content.parts[0], "text", None)
        text = (text or "").strip()
        if not text:
            return default
        result = default.copy()
        for line in text.split("\n"):
            line = line.strip()
            if line.upper().startswith("LIGHTING:"):
                result["lighting"] = line.split(":", 1)[1].strip()
            elif line.upper().startswith("PLACEMENT:"):
                result["placement"] = line.split(":", 1)[1].strip()
            elif line.upper().startswith("INTEGRATION:"):
                result["integration"] = line.split(":", 1)[1].strip()
            elif line.upper().startswith("POSITION:"):
                pos = line.split(":", 1)[1].strip().lower()
                if pos in ("bottom_left", "bottom_center", "bottom_right"):
                    result["position"] = pos
        return result
    except Exception:
        return default


def _remove_background(image_path: Path) -> "Image.Image":
    """Remove background from image using rembg. Returns PIL Image with RGBA."""
    try:
        from rembg import remove as rembg_remove
        from PIL import Image
    except ImportError as e:
        raise RuntimeError(
            "Compositing requires rembg. Install with: pip install rembg"
        ) from e
    import io
    with open(image_path, "rb") as f:
        input_bytes = f.read()
    output_bytes = rembg_remove(input_bytes)
    return Image.open(io.BytesIO(output_bytes)).convert("RGBA")


def _composite_plant_onto_background(
    plant_rgba: "Image.Image",
    background_path: Path,
    output_path: Path,
    *,
    position: str = "bottom_center",
    scale: float = 0.35,
) -> Path:
    """
    Composite plant (RGBA) onto background. Position: bottom_center, bottom_left, bottom_right.
    scale: plant height as fraction of background height (0.2–0.5).
    """
    from PIL import Image
    bg = Image.open(background_path).convert("RGBA")
    bw, bh = bg.size
    pw, ph = plant_rgba.size
    # Scale plant to fit
    target_h = int(bh * scale)
    ratio = target_h / ph if ph else 1
    new_w = int(pw * ratio)
    new_h = int(ph * ratio)
    plant_scaled = plant_rgba.resize((max(1, new_w), max(1, new_h)), Image.Resampling.LANCZOS)
    pw, ph = plant_scaled.size
    # Position: bottom_center, bottom_left, bottom_right
    y = bh - ph - int(bh * 0.02)
    if position == "bottom_center":
        x = (bw - pw) // 2
    elif position == "bottom_left":
        x = int(bw * 0.1)
    else:
        x = bw - pw - int(bw * 0.1)
    x = max(0, min(x, bw - pw))
    y = max(0, min(y, bh - ph))
    composite = bg.copy()
    composite.paste(plant_scaled, (x, y), plant_scaled)
    result = composite
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.convert("RGB").save(str(output_path), "PNG")
    return output_path


def _generate_with_compositing(
    frame: dict[str, Any],
    evolution: dict[str, Any],
    output_path: Path,
    reference_image_path: Path,
    backend: str,
) -> Path:
    """
    Generate plant only, remove background, composite onto reference.
    Uses vision to analyze reference scene so the plant matches lighting/atmosphere.
    Guarantees background preservation.
    """
    import tempfile
    species_name = evolution.get("species_id", "plant").replace("_", " ").title()
    loc_desc = evolution.get("environment_context", "")
    scene_analysis = _analyze_scene_from_image(reference_image_path)
    scene_context = scene_analysis if any(scene_analysis.get(k) for k in ("lighting", "placement", "integration")) else None
    prompt = build_image_prompt(
        frame,
        location_description=loc_desc,
        species_name=species_name,
        plant_only_for_compositing=True,
        scene_context=scene_context,
    )
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        temp_plant = Path(tf.name)
    try:
        if backend == "nanobanana":
            _generate_nanobanana(prompt, temp_plant, None, use_inpainting_mode=False)
        elif backend == "openai":
            _generate_openai(prompt, temp_plant, None)
        else:
            raise RuntimeError("Compositing requires nanobanana or openai backend")
        plant_rgba = _remove_background(temp_plant)
        position = scene_analysis.get("position", "bottom_center")
        if position not in ("bottom_left", "bottom_center", "bottom_right"):
            position = "bottom_center"
        return _composite_plant_onto_background(
            plant_rgba, reference_image_path, output_path, position=position
        )
    finally:
        if temp_plant.exists():
            temp_plant.unlink(missing_ok=True)


def _generate_openai(
    prompt: str,
    output_path: Path,
    reference_image_path: str | Path | None,
) -> Path:
    """Call OpenAI Images API (DALL·E 3). Requires OPENAI_API_KEY."""
    try:
        import openai
        client = openai.OpenAI()
        kwargs = {"model": "dall-e-3", "prompt": prompt, "size": "1024x1024", "n": 1}
        if reference_image_path:
            # DALL·E 3 can use image as reference in a follow-up or via editing API
            pass
        resp = client.images.generate(**kwargs)
        url = resp.data[0].url
        # Optionally download and save
        import urllib.request
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, str(output_path))
        return Path(output_path)
    except Exception as e:
        raise RuntimeError(f"OpenAI image generation failed: {e}") from e


def _generate_local(
    prompt: str,
    output_path: Path,
    reference_image_path: str | Path | None,
) -> Path:
    """Placeholder for local model (Stable Diffusion, etc.)."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).with_suffix(".prompt.txt").write_text(prompt, encoding="utf-8")
    return Path(output_path)


def run_agent3(
    visual_evolution_path: str | Path,
    output_dir: str | Path,
    *,
    backend: str = "placeholder",
    reference_image_path: str | Path | None = None,
    max_frames: int | None = None,
    consistent_frames: bool = True,
    create_video: bool = True,
    video_fps: float = 2.0,
) -> list[Path]:
    """
    For each timestamp in the Visual Evolution JSON, generate an image
    and save to output_dir. Returns list of output paths.

    consistent_frames: when True (default), each frame uses the previous frame
        as reference for visual consistency (evolution-style image generation).
    create_video: when True, stitch frames into an MP4 video (requires imageio[ffmpeg]).
    video_fps: frames per second for the output video.
    """
    with open(visual_evolution_path, "r") as f:
        evolution = json.load(f)

    timeline = evolution.get("timeline", [])
    if max_frames is not None:
        timeline = timeline[:max_frames]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    prev_path: Path | None = None
    prev_ts: str | None = None

    for i, frame in enumerate(timeline):
        ts = frame.get("timestamp", f"year_{i}").replace(" ", "_")
        out_file = output_dir / f"frame_{i:04d}_{ts}.png"
        p = generate_image_for_frame(
            frame,
            evolution,
            out_file,
            backend=backend,
            reference_image_path=reference_image_path if i == 0 else None,
            previous_frame_path=prev_path if consistent_frames else None,
            previous_timestamp=prev_ts if consistent_frames else None,
        )
        paths.append(p)
        if p.suffix == ".png":
            prev_path = p
            prev_ts = frame.get("timestamp", f"Year {i}")

    if create_video and paths and any(p.suffix == ".png" for p in paths):
        _create_video_from_frames(paths, output_dir, fps=video_fps)

    return paths


def _create_video_from_frames(
    frame_paths: list[Path],
    output_dir: Path,
    fps: float = 2.0,
    video_name: str = "timelapse.mp4",
) -> Path | None:
    """
    Stitch PNG frames into an MP4 video. Requires imageio and ffmpeg.
    Returns path to video file or None if failed.
    """
    png_paths = [p for p in frame_paths if p.suffix.lower() == ".png"]
    if not png_paths:
        return None
    try:
        import imageio.v3 as iio
    except ImportError:
        print("  (Install imageio[ffmpeg] to create video: pip install imageio[ffmpeg])")
        return None
    out_path = output_dir / video_name
    try:
        frames = [iio.imread(p) for p in png_paths]
        iio.imwrite(out_path, frames, fps=fps, codec="libx264")
        print(f"  ✓ Video saved: {out_path} ({len(frames)} frames, {fps} fps)")
        return out_path
    except Exception as e:
        print(f"  (Video creation skipped: {e})")
        return None


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    evo_path = root / "output" / "visual_evolution_example.json"
    if not evo_path.exists():
        print("Run Agent 2 first to generate visual_evolution_example.json")
    else:
        out_dir = root / "output" / "timelapse_frames"
        result = run_agent3(evo_path, out_dir, max_frames=5)
        print("Generated", len(result), "frame files under", out_dir)
