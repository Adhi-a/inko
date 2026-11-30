"""Inko's fine art painting web application with text-to-image, image editing, reference guidance, dark mode, and ink-wash / normal style modes."""

import html
import json
import math
import os
import tempfile
import uuid
from pathlib import Path
from urllib.parse import quote

# ZeroGPU must initialize before modules that import torch on HF Spaces.
try:
    import spaces  # isort: split
except ImportError:
    class _MockSpaces:
        def GPU(self, *args, **kwargs):
            def decorator(fn):
                return fn
            return decorator
    spaces = _MockSpaces()

import gradio as gr
import gradio.routes
import numpy as np
from PIL import Image, ImageFile
import torch

ImageFile.LOAD_TRUNCATED_IMAGES = True

# Windows fix: force synchronous upload moves to prevent race conditions where
# background tasks are still copying files while preprocessing reads them.
if hasattr(gradio.routes, "upload_fn"):
    _orig_upload_fn = gradio.routes.upload_fn

    async def _safe_upload_fn(*args, **kwargs):
        kwargs["force_move"] = True
        return await _orig_upload_fn(*args, **kwargs)

    gradio.routes.upload_fn = _safe_upload_fn

from demo.generation import (
    CANVASES,
    HISTORY_LIMIT,
    append_history,
    canvas_selection,
    delete_results,
    enhance_prompt,
    fallback_canvas,
    read_record,
    sampling_settings,
    save_image,
    validate_dimensions,
    validate_prompt,
)
from src.pipeline import InkoPipeline

MODEL_ID = os.environ.get("INKO_MODEL_ID", "kaupane/Inko")
DEVICE = os.environ.get("INKO_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

pipe = InkoPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32 if DEVICE == "cpu" else torch.bfloat16,
).to(DEVICE)

HERE = Path(__file__).resolve().parent
SHOWCASE_DIR = HERE / "showcase"
SHOWCASE = json.loads((SHOWCASE_DIR / "prompts.json").read_text(encoding="utf-8")) if (SHOWCASE_DIR / "prompts.json").is_file() else []
RESULT_DIR = Path(tempfile.mkdtemp(prefix="inko-results-"))
gr.set_static_paths(paths=[SHOWCASE_DIR, RESULT_DIR])
PROGRESS = gr.Progress()
ACTIVITY_INDICATOR = (
    '<div class="activity-indicator" role="progressbar" '
    'aria-label="Request in progress"><span></span></div>'
)

INK_WASH_PREFIX = (
    "Ink wash painting, fluid monochrome ink wash fine art, elegant tonal gradations of black ink on textured paper, "
    "visible brush strokes, soft ink diffusion, serene atmosphere, "
)
INK_WASH_NEGATIVE = (
    "calligraphy, text, writing, characters, letters, words, stamps, seals, signatures, "
    "photorealistic, 3d render, plastic, glossy, neon, oversaturated vibrant rainbow colors, digital rendering"
)


def image_url(path):
    return "/gradio_api/file=" + quote(str(Path(path).resolve()), safe="/")


def carousel_html():
    if not SHOWCASE:
        return ""
    cards = "".join(
        f'<button type="button" class="painting-card" data-index="{index}" '
        f'aria-label="Use {html.escape(item["title"], quote=True)}">'
        f'<img src="{image_url(SHOWCASE_DIR / item["thumbnail"])}" '
        f'width="{round(164 * item["width"] / item["height"])}" height="164" '
        f'alt="{html.escape(item["title"], quote=True)}" draggable="false">'
        f"<span>{html.escape(item['title'])}</span></button>"
        for index, item in enumerate(SHOWCASE)
    )
    duplicate = cards.replace('type="button"', 'type="button" tabindex="-1"')
    return (
        '<div class="showcase-strip" aria-label="Painting examples">'
        f'<div class="showcase-track"><div class="showcase-group">{cards}</div>'
        f'<div class="showcase-group" aria-hidden="true">{duplicate}</div></div></div>'
        '<div class="showcase-caption"><span>Choose a painting to load its prompt and settings.</span>'
        '<button type="button" class="motion-toggle" aria-label="Pause carousel">'
        '<span class="motion-icon" aria-hidden="true">Ⅱ</span>'
        '<span class="motion-label">Pause</span></button></div>'
    )


def history_html(records, selected_path=None):
    if not records:
        return '<p class="history-empty">Your recent generations will appear here.</p>'
    cards = "".join(
        f'<button type="button" class="history-card" data-index="{index}" '
        f'aria-pressed="{str(record["image"] == selected_path).lower()}" '
        f'aria-label="Generation {index + 1}, seed {record["seed"]}">'
        f'<img src="{image_url(record["image"])}" alt="Generation {index + 1}" '
        f'loading="lazy" draggable="false"></button>'
        for index, record in enumerate(records)
    )
    return (
        f'<div class="history-heading">Your generations <span>{len(records)} / {HISTORY_LIMIT}</span></div>'
        f'<div class="history-strip" aria-label="Generation history">{cards}</div>'
    )


def recipe_text(record):
    mode_name = {
        "txt2img": "Text to Painting",
        "img2img": f"Image Edit (Strength {record.get('strength', 1.0):.2f})",
        "ref": f"Reference Guided (Strength {record.get('strength', 1.0):.2f})",
    }.get(record.get("mode"), record.get("kind", "Generated"))
    style_label = "Ink-Wash" if record.get("style") == "ink_wash" else "Normal Style"
    return (
        f"**{mode_name}** ({style_label}) · {record['width']} × {record['height']} · "
        f"{record['steps']} steps · CFG {record['guidance']:g} · Seed {record['seed']}"
    )


def fit_dimensions_to_ratio(orig_width, orig_height, resolution_tier="Standard"):
    target_area = 1280 * 1280 if resolution_tier == "Large" else 896 * 896
    ratio = max(0.2, min(5.0, orig_width / max(1, orig_height)))
    w = round(math.sqrt(target_area * ratio) / 16) * 16
    h = round(math.sqrt(target_area / ratio) / 16) * 16
    w = max(480, min(1920, int(w)))
    h = max(480, min(1920, int(h)))
    return w, h


def extract_editor_data(editor_value):
    if editor_value is None:
        return None, None
    if isinstance(editor_value, Image.Image):
        return editor_value, None
    if isinstance(editor_value, dict):
        bg = editor_value.get("background")
        if bg is None:
            bg = editor_value.get("composite")
        layers = editor_value.get("layers", [])
        mask = None
        if layers:
            for layer in layers:
                if layer is None:
                    continue
                alpha = layer.split()[-1] if layer.mode in ("RGBA", "LA") else layer.convert("L")
                extrema = alpha.getextrema()
                if extrema and extrema[1] > 10:
                    if mask is None:
                        mask = alpha
                    else:
                        mask = Image.fromarray(np.maximum(np.array(mask), np.array(alpha)))
        return bg, mask
    return None, None


def canvas_ui(aspect, resolution, width, height, enhance):
    try:
        w, h = fallback_canvas(aspect, resolution, width, height)
    except ValueError as error:
        return (
            gr.update(visible=aspect == "Custom"),
            gr.update(visible=aspect != "Custom"),
            str(error),
        )
    if enhance and aspect != "Custom" and "Auto" in (aspect, resolution):
        text = "Auto canvas · chosen during enhancement"
    else:
        text = f"{w} × {h} pixels"
    return (
        gr.update(visible=aspect == "Custom"),
        gr.update(visible=aspect != "Custom"),
        text,
    )


def update_mode_visibility(selected_mode):
    return (
        gr.update(visible=selected_mode == "🎨 Text to Painting"),
        gr.update(visible=selected_mode == "🖌️ Edit Painting"),
        gr.update(visible=selected_mode == "🖼️ Use Reference Image"),
    )


def interaction_updates(is_busy):
    updates = {
        control: gr.update(interactive=not is_busy) for control in input_controls
    }
    if not is_busy:
        updates[generate_button] = gr.update(value="Generate Painting", interactive=True)
    return updates


def prepare_request(
    style_preset_val,
    mode_selection,
    txt_prompt_val,
    edit_editor_val,
    edit_prompt_val,
    edit_strength_val,
    ref_image_val,
    ref_prompt_val,
    ref_strength_val,
    enhance_val,
    aspect_val,
    resolution_val,
    width_val,
    height_val,
    seed_val,
    randomize_seed_val,
    steps_val,
    guidance_val,
    negative_prompt_val,
):
    """Validate request, process images/masks, apply style mode, and construct payload."""
    yield {
        busy: True,
        status: "Preparing generation request…",
        progress_display: ACTIVITY_INDICATOR,
        reuse_button: gr.update(interactive=False),
        send_to_edit_button: gr.update(interactive=False),
        send_to_ref_button: gr.update(interactive=False),
        delete_button: gr.update(interactive=False),
        **interaction_updates(True),
        generate_button: gr.update(value="Preparing…", interactive=False),
    }

    try:
        sampling = sampling_settings(seed_val, randomize_seed_val, steps_val, guidance_val)
        neg_text = negative_prompt_val.strip() if negative_prompt_val else ""
        is_ink_wash = (style_preset_val == "🖌️ Ink-Wash Style (Pre-defined)")

        if mode_selection == "🎨 Text to Painting":
            raw_prompt = validate_prompt(txt_prompt_val, pipe.tokenizer)
            if is_ink_wash:
                prompt_to_use = f"{INK_WASH_PREFIX}{raw_prompt}"
                neg_to_use = f"{neg_text}, {INK_WASH_NEGATIVE}".strip(", ")
            else:
                prompt_to_use = raw_prompt
                neg_to_use = neg_text

            prepared = enhance_prompt(
                prompt_to_use, enhance_val, aspect_val, resolution_val, width_val, height_val, pipe.tokenizer
            )
            req = prepared | sampling | {
                "mode": "txt2img",
                "style": "ink_wash" if is_ink_wash else "normal",
                "negative_prompt": neg_to_use,
                "image_path": None,
                "mask_path": None,
                "strength": 1.0,
            }

        elif mode_selection == "🖌️ Edit Painting":
            bg_img, mask_img = extract_editor_data(edit_editor_val)
            if bg_img is None:
                raise ValueError("Upload an image in the Edit Painting tab to edit.")
            raw_prompt = validate_prompt(edit_prompt_val, pipe.tokenizer)
            if is_ink_wash:
                prompt_to_use = f"{INK_WASH_PREFIX}{raw_prompt}"
                neg_to_use = f"{neg_text}, {INK_WASH_NEGATIVE}".strip(", ")
            else:
                prompt_to_use = raw_prompt
                neg_to_use = neg_text

            if aspect_val == "Auto":
                w, h = fit_dimensions_to_ratio(bg_img.width, bg_img.height, resolution_val)
            else:
                w, h = fallback_canvas(aspect_val, resolution_val, width_val, height_val)

            input_path = RESULT_DIR / f"input-{uuid.uuid4().hex}.png"
            bg_img.convert("RGB").save(input_path)

            mask_path = None
            if mask_img is not None:
                mask_path = RESULT_DIR / f"mask-{uuid.uuid4().hex}.png"
                mask_img.convert("L").save(mask_path)

            notice_text = (
                "Inpainting on masked area"
                if mask_img is not None
                else f"Image-to-image edit (strength {edit_strength_val:.2f})"
            )
            if is_ink_wash:
                notice_text += " · Ink-wash style applied"

            req = sampling | {
                "mode": "img2img",
                "style": "ink_wash" if is_ink_wash else "normal",
                "prompt": prompt_to_use,
                "width": w,
                "height": h,
                "strength": float(edit_strength_val),
                "image_path": str(input_path),
                "mask_path": str(mask_path) if mask_path else None,
                "negative_prompt": neg_to_use,
                "notice": notice_text,
            }

        elif mode_selection == "🖼️ Use Reference Image":
            if ref_image_val is None:
                raise ValueError("Upload a reference image in the Reference Image tab.")
            raw_prompt = validate_prompt(ref_prompt_val, pipe.tokenizer)
            if is_ink_wash:
                prompt_to_use = f"{INK_WASH_PREFIX}{raw_prompt}"
                neg_to_use = f"{neg_text}, {INK_WASH_NEGATIVE}".strip(", ")
            else:
                prompt_to_use = raw_prompt
                neg_to_use = neg_text

            if aspect_val == "Auto":
                w, h = fit_dimensions_to_ratio(ref_image_val.width, ref_image_val.height, resolution_val)
            else:
                w, h = fallback_canvas(aspect_val, resolution_val, width_val, height_val)

            ref_path = RESULT_DIR / f"ref-{uuid.uuid4().hex}.png"
            ref_image_val.convert("RGB").save(ref_path)

            notice_text = f"Reference guided (influence {ref_strength_val:.2f})"
            if is_ink_wash:
                notice_text += " · Ink-wash style applied"

            req = sampling | {
                "mode": "ref",
                "style": "ink_wash" if is_ink_wash else "normal",
                "prompt": prompt_to_use,
                "width": w,
                "height": h,
                "strength": float(ref_strength_val),
                "image_path": str(ref_path),
                "mask_path": None,
                "negative_prompt": neg_to_use,
                "notice": notice_text,
            }
        else:
            raise ValueError("Unknown generation mode.")

    except ValueError as error:
        raise gr.Error(str(error)) from error

    yield {
        pending: req,
        status: "Generating painting…",
        generate_button: gr.update(value="Painting…", interactive=False),
    }


def gpu_duration(request, progress=PROGRESS):
    area_scale = (request["width"] * request["height"] / 896**2) ** 2
    forwards = request["steps"] * (1 if request["guidance"] == 1 else 2)
    return 20 + math.ceil(0.025 * forwards * area_scale)


@spaces.GPU(duration=gpu_duration)
def generate(request: dict, progress=PROGRESS) -> str:
    """Generate a painting PNG with embedded settings and metadata."""
    try:
        prompt = validate_prompt(request["prompt"], pipe.tokenizer)
        width, height = validate_dimensions(request["width"], request["height"])
        sampling = sampling_settings(
            request["seed"], False, request["steps"], request["guidance"]
        )
    except (ValueError, KeyError, TypeError) as error:
        raise gr.Error(str(error)) from error

    image_pil = None
    if request.get("image_path") and Path(request["image_path"]).is_file():
        image_pil = Image.open(request["image_path"])

    mask_pil = None
    if request.get("mask_path") and Path(request["mask_path"]).is_file():
        mask_pil = Image.open(request["mask_path"])

    strength = request.get("strength", 1.0)
    neg_prompt = request.get("negative_prompt", "")

    image = pipe(
        prompt,
        image=image_pil,
        mask_image=mask_pil,
        strength=strength,
        height=height,
        width=width,
        num_inference_steps=sampling["steps"],
        guidance_scale=sampling["guidance"],
        negative_prompt=neg_prompt,
        generator=torch.Generator(device="cpu").manual_seed(sampling["seed"]),
        progress_callback=lambda current, total: progress(
            (current, total), desc="Painting artwork"
        ),
    ).images[0]

    record = {
        "prompt": prompt,
        "width": width,
        "height": height,
        **sampling,
        "model": MODEL_ID,
        "sampler": "Euler",
        "mode": request.get("mode", "txt2img"),
        "style": request.get("style", "ink_wash"),
        "strength": strength,
        "notice": request.get("notice", ""),
    }
    return save_image(image, record, RESULT_DIR)


def display_updates(record, records):
    return {
        selected: record,
        output: record["image"],
        used_prompt: record["prompt"],
        recipe: gr.update(value=recipe_text(record), visible=True),
        result_notice: gr.update(
            value=record.get("notice", ""), visible=bool(record.get("notice"))
        ),
        history_gallery: history_html(records, record["image"]),
        reuse_button: gr.update(interactive=True),
        send_to_edit_button: gr.update(interactive=True),
        send_to_ref_button: gr.update(interactive=True),
        delete_button: gr.update(
            visible=record.get("kind") == "Generated", interactive=True
        ),
    }


def commit_result(path, records):
    record = read_record(path, RESULT_DIR)
    updated = append_history(records, record, RESULT_DIR)
    return {
        **display_updates(record, updated),
        history: updated,
        busy: False,
        status: "",
        progress_display: "",
        **interaction_updates(False),
        seed: gr.update(value=record["seed"], interactive=True),
        width: gr.update(value=record["width"], interactive=True),
        height: gr.update(value=record["height"], interactive=True),
        canvas_label: f"{record['width']} × {record['height']} pixels",
    }


def restore_record(record, records):
    ratio, size = canvas_selection(record["width"], record["height"])
    return {
        **display_updates(record, records),
        prompt: record["prompt"],
        enhance: False,
        aspect: ratio,
        resolution: gr.update(value=size, visible=ratio != "Custom"),
        custom_canvas: gr.update(visible=ratio == "Custom"),
        width: record["width"],
        height: record["height"],
        seed: record["seed"],
        randomize_seed: False,
        steps: record["steps"],
        guidance: record["guidance"],
        canvas_label: f"{record['width']} × {record['height']} pixels",
        status: "",
    }


def select_example(is_busy, records, event: gr.SelectData):
    if is_busy:
        raise gr.Error("Wait for the current generation before selecting another image.")
    index = event.index
    if type(index) is not int or not 0 <= index < len(SHOWCASE):
        raise gr.Error("Select an available example.")
    item = SHOWCASE[index]
    record = item | {"image": str(SHOWCASE_DIR / item["file"]), "kind": "Example"}
    return restore_record(record, records)


def select_history(is_busy, records, event: gr.SelectData):
    if is_busy:
        raise gr.Error("Wait for the current generation before selecting another image.")
    index = event.index
    if type(index) is not int or not 0 <= index < len(records):
        raise gr.Error("Select an available generation.")
    return restore_record(records[index], records)


def delete_selected(record, is_busy, records):
    if is_busy:
        raise gr.Error("Wait for the current generation before deleting an image.")
    index = next(
        (
            index
            for index, item in enumerate(records)
            if record is not None and item["image"] == record["image"]
        ),
        None,
    )
    if index is None:
        raise gr.Error("Select an image from your generation history to delete.")
    updated = records[:index] + records[index + 1 :]
    if updated:
        changes = restore_record(updated[min(index, len(updated) - 1)], updated)
    else:
        changes = {
            selected: None,
            output: None,
            used_prompt: "",
            recipe: gr.update(value="", visible=False),
            result_notice: gr.update(value="", visible=False),
            history_gallery: history_html([]),
            reuse_button: gr.update(interactive=False),
            send_to_edit_button: gr.update(interactive=False),
            send_to_ref_button: gr.update(interactive=False),
            delete_button: gr.update(visible=False, interactive=False),
            status: "",
        }
    delete_results([records[index]], RESULT_DIR)
    return {**changes, history: updated}


def reuse_prompt(record, is_busy):
    if is_busy or record is None:
        return {prompt: gr.skip()}
    ratio, size = canvas_selection(record["width"], record["height"])
    return {
        mode: "🎨 Text to Painting",
        txt2img_box: gr.update(visible=True),
        edit_box: gr.update(visible=False),
        ref_box: gr.update(visible=False),
        prompt: record["prompt"],
        enhance: False,
        aspect: ratio,
        resolution: gr.update(value=size, visible=ratio != "Custom"),
        custom_canvas: gr.update(visible=ratio == "Custom"),
        width: record["width"],
        height: record["height"],
        canvas_label: f"{record['width']} × {record['height']} pixels",
    }


def send_to_editor(record, is_busy):
    if is_busy or record is None:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    return (
        "🖌️ Edit Painting",
        gr.update(visible=False),
        gr.update(visible=True),
        gr.update(visible=False),
        {"background": record["image"], "layers": [], "composite": record["image"]},
        record.get("prompt", ""),
    )


def send_to_reference(record, is_busy):
    if is_busy or record is None:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    return (
        "🖼️ Use Reference Image",
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=True),
        record["image"],
        record.get("prompt", ""),
    )


def failed_request(record):
    return {
        busy: False,
        status: "The request failed. You can try again with the same settings.",
        progress_display: "",
        reuse_button: gr.update(interactive=record is not None),
        send_to_edit_button: gr.update(interactive=record is not None),
        send_to_ref_button: gr.update(interactive=record is not None),
        delete_button: gr.update(interactive=record is not None),
        **interaction_updates(False),
    }


def clear_history(records):
    delete_results(records, RESULT_DIR)


THEME_TOGGLE_JS = """
<script>
function toggleTheme() {
    const isDark = document.documentElement.classList.toggle('dark');
    document.body.classList.toggle('dark', isDark);
    const container = document.querySelector('.gradio-container');
    if (container) container.classList.toggle('dark', isDark);
    const btn = document.getElementById('theme-toggle-btn');
    if (btn) btn.innerText = isDark ? '☀️ Light' : '🌙 Dark';
    try { localStorage.setItem('inko-theme', isDark ? 'dark' : 'light'); } catch(e){}
}
(function() {
    try {
        if (localStorage.getItem('inko-theme') === 'dark') {
            document.documentElement.classList.add('dark');
            document.body.classList.add('dark');
            window.addEventListener('DOMContentLoaded', () => {
                const btn = document.getElementById('theme-toggle-btn');
                if (btn) btn.innerText = '☀️ Light';
            });
        }
    } catch(e){}
})();
</script>
"""

with gr.Blocks(
    title="Inko - Fine Art Studio",
    delete_cache=(3600, 3600),
) as demo:
    history = gr.State([], delete_callback=clear_history)
    selected = gr.State(None)
    busy = gr.State(False)
    pending = gr.JSON(visible=False)
    completed = gr.File(visible=False, type="filepath")

    gr.HTML(
        '<header class="inko-header"><div><h1>Inko<span class="ink-dot">.</span></h1>'
        "<p>A 0.5B diffusion transformer for fine art painting, editing, and reference guidance.</p></div>"
        '<nav aria-label="Project links">'
        '<button id="theme-toggle-btn" type="button" class="theme-toggle-btn" onclick="toggleTheme()" aria-label="Toggle dark mode">🌙 Dark</button>'
        '<a href="https://huggingface.co/kaupane/Inko" target="_blank" rel="noopener noreferrer">Model ↗</a>'
        '<a href="https://github.com/Mtrya/inko" target="_blank" rel="noopener noreferrer">Code ↗</a>'
        "</nav></header>",
        container=False,
        apply_default_css=False,
        elem_id="inko-brand",
    )

    if (HERE / "gallery.js").is_file():
        showcase = gr.HTML(
            carousel_html(),
            js_on_load=(HERE / "gallery.js").read_text(),
            elem_id="showcase-carousel",
            apply_default_css=False,
        )
    else:
        showcase = gr.HTML(carousel_html(), elem_id="showcase-carousel", apply_default_css=False)

    with gr.Row(equal_height=False, elem_id="workspace"):
        with gr.Column(scale=5, min_width=320, elem_id="prompt-panel"):
            style_preset = gr.Radio(
                ["🖌️ Ink-Wash Style (Pre-defined)", "🎨 Normal Style (Prompt-based)"],
                value="🖌️ Ink-Wash Style (Pre-defined)",
                label="Artistic Style Mode",
                info="Ink-Wash enforces authentic Chinese ink-wash aesthetics; Normal style generates directly based on your prompt.",
            )

            mode = gr.Radio(
                ["🎨 Text to Painting", "🖌️ Edit Painting", "🖼️ Use Reference Image"],
                value="🎨 Text to Painting",
                label="Generation Mode",
                info="Choose to paint from scratch, edit an existing image, or use a reference image.",
            )

            with gr.Column(visible=True) as txt2img_box:
                prompt = gr.Textbox(
                    label="Your prompt",
                    lines=4,
                    max_lines=10,
                    placeholder="Describe your painting in English or Chinese…",
                )
                enhance = gr.Checkbox(
                    value=True,
                    label="Enhance prompt with DeepSeek",
                    info="Adds visual detail and chooses canvas settings if DEEPSEEK_API_KEY is configured.",
                )

            with gr.Column(visible=False) as edit_box:
                edit_image = gr.ImageEditor(
                    label="Upload image to edit (optional: use the brush to mask areas you want changed)",
                    type="pil",
                    sources=["upload", "clipboard"],
                    brush=gr.Brush(colors=["#ff0000"], default_size=24),
                )
                edit_prompt = gr.Textbox(
                    label="Edit instruction",
                    lines=3,
                    max_lines=6,
                    placeholder="Describe what to add, remove, or modify (e.g. 'Add a small stone bridge over the river')…",
                )
                edit_strength = gr.Slider(
                    0.05, 1.0, value=0.65, step=0.05,
                    label="Edit strength",
                    info="Lower values (0.2–0.5) retain source details; higher values (0.6–0.9) create more extensive edits.",
                )

            with gr.Column(visible=False) as ref_box:
                ref_image = gr.Image(
                    label="Upload reference image (guides composition and color layout)",
                    type="pil",
                    sources=["upload", "clipboard"],
                )
                ref_prompt = gr.Textbox(
                    label="Prompt for your new painting",
                    lines=3,
                    max_lines=6,
                    placeholder="Describe your new subject and style…",
                )
                ref_strength = gr.Slider(
                    0.1, 1.0, value=0.60, step=0.05,
                    label="Reference influence strength",
                    info="Controls how strongly the reference image guides overall composition and colors.",
                )

            with gr.Accordion("Canvas & Resolution", open=False):
                aspect = gr.Radio(
                    ["Auto", *CANVASES["Standard"], "Custom"],
                    value="Auto",
                    label="Aspect ratio",
                )
                resolution = gr.Radio(
                    ["Auto", *CANVASES],
                    value="Auto",
                    label="Resolution",
                    info="Standard ≈ 896² pixels · Large ≈ 1280² pixels",
                )
                with gr.Row(visible=False) as custom_canvas:
                    width = gr.Slider(480, 1920, value=896, step=16, label="Width (pixels)")
                    height = gr.Slider(480, 1920, value=896, step=16, label="Height (pixels)")
                canvas_label = gr.Markdown(
                    "Auto canvas · chosen automatically", elem_classes=["canvas-note"]
                )

            with gr.Accordion("Sampling Settings", open=False):
                randomize_seed = gr.Checkbox(value=True, label="Randomize seed")
                seed = gr.Number(
                    value=42, minimum=0, maximum=2**31 - 1, precision=0, label="Seed"
                )
                steps = gr.Slider(
                    10,
                    50,
                    value=pipe.config["num_inference_steps"],
                    step=1,
                    label="Steps",
                )
                guidance = gr.Slider(
                    0, 10, value=pipe.config["guidance_scale"], step=0.1, label="CFG (Guidance Scale)"
                )
                negative_prompt = gr.Textbox(
                    label="Negative prompt",
                    lines=2,
                    placeholder="Elements or styles to avoid…",
                )

            generate_button = gr.Button(
                "Generate Painting", variant="primary", elem_id="generate-button"
            )
            status = gr.Markdown("", elem_id="generation-status")
            progress_display = gr.HTML(
                "", elem_id="generation-progress", apply_default_css=False
            )

        with gr.Column(scale=7, min_width=320, elem_id="result-panel"):
            output = gr.Image(
                label="Selected painting",
                show_label=False,
                type="filepath",
                format="png",
                interactive=False,
                height="58vh",
                buttons=["download", "fullscreen"],
                placeholder="Your painting will appear here.",
                elem_id="result-viewer",
            )
            recipe = gr.Markdown("", visible=False, elem_classes=["result-recipe"])
            result_notice = gr.Markdown(
                "", visible=False, elem_classes=["result-notice"]
            )

            with gr.Row():
                reuse_button = gr.Button("📋 Use this prompt", interactive=False, size="sm")
                send_to_edit_button = gr.Button("🖌️ Send to Image Edit", interactive=False, size="sm")
                send_to_ref_button = gr.Button("🖼️ Use as Reference", interactive=False, size="sm")
                delete_button = gr.Button("🗑️ Delete image", size="sm", visible=False, elem_id="delete-image")

            used_prompt = gr.Textbox(
                label="Prompt used",
                lines=4,
                max_lines=8,
                interactive=False,
                buttons=["copy"],
            )

            history_gallery = gr.HTML(
                history_html([]),
                js_on_load=(HERE / "gallery.js").read_text() if (HERE / "gallery.js").is_file() else None,
                elem_id="result-history",
                apply_default_css=False,
            )

    input_controls = [
        style_preset,
        mode,
        prompt,
        edit_image,
        edit_prompt,
        edit_strength,
        ref_image,
        ref_prompt,
        ref_strength,
        enhance,
        aspect,
        resolution,
        width,
        height,
        randomize_seed,
        seed,
        steps,
        guidance,
        negative_prompt,
        generate_button,
    ]
    request_inputs = [
        style_preset,
        mode,
        prompt,
        edit_image,
        edit_prompt,
        edit_strength,
        ref_image,
        ref_prompt,
        ref_strength,
        enhance,
        aspect,
        resolution,
        width,
        height,
        seed,
        randomize_seed,
        steps,
        guidance,
        negative_prompt,
    ]
    result_outputs = [
        selected,
        output,
        used_prompt,
        recipe,
        result_notice,
        history_gallery,
        reuse_button,
        send_to_edit_button,
        send_to_ref_button,
        delete_button,
    ]
    restore_outputs = [
        *result_outputs,
        *input_controls,
        custom_canvas,
        canvas_label,
        status,
    ]
    busy_outputs = [
        busy,
        status,
        progress_display,
        reuse_button,
        send_to_edit_button,
        send_to_ref_button,
        delete_button,
        *input_controls,
    ]

    mode.input(
        update_mode_visibility,
        inputs=[mode],
        outputs=[txt2img_box, edit_box, ref_box],
        queue=False,
        api_visibility="private",
    )

    gr.on(
        triggers=[
            aspect.input,
            resolution.input,
            width.input,
            height.input,
            enhance.input,
        ],
        fn=canvas_ui,
        inputs=[aspect, resolution, width, height, enhance],
        outputs=[custom_canvas, resolution, canvas_label],
        queue=False,
        trigger_mode="always_last",
        show_progress="hidden",
        api_visibility="private",
    )

    showcase.select(
        select_example,
        inputs=[busy, history],
        outputs=restore_outputs,
        queue=False,
        api_visibility="private",
    )
    history_gallery.select(
        select_history,
        inputs=[busy, history],
        outputs=restore_outputs,
        queue=False,
        api_visibility="private",
    )
    delete_button.click(
        delete_selected,
        inputs=[selected, busy, history],
        outputs=[*restore_outputs, history],
        queue=False,
        api_visibility="private",
    )
    reuse_button.click(
        reuse_prompt,
        inputs=[selected, busy],
        outputs=[
            mode,
            txt2img_box,
            edit_box,
            ref_box,
            prompt,
            enhance,
            aspect,
            resolution,
            custom_canvas,
            width,
            height,
            canvas_label,
        ],
        queue=False,
        api_visibility="private",
    )
    send_to_edit_button.click(
        send_to_editor,
        inputs=[selected, busy],
        outputs=[mode, txt2img_box, edit_box, ref_box, edit_image, edit_prompt],
        queue=False,
        api_visibility="private",
    )
    send_to_ref_button.click(
        send_to_reference,
        inputs=[selected, busy],
        outputs=[mode, txt2img_box, edit_box, ref_box, ref_image, ref_prompt],
        queue=False,
        api_visibility="private",
    )

    preparation = gr.on(
        triggers=[generate_button.click, prompt.submit, edit_prompt.submit, ref_prompt.submit],
        fn=prepare_request,
        inputs=request_inputs,
        outputs=[pending, *busy_outputs],
        api_name="prepare_prompt",
        trigger_mode="once",
        show_progress="full",
        show_progress_on=progress_display,
    )
    generation = preparation.success(
        generate,
        inputs=pending,
        outputs=completed,
        api_name="generate",
        show_progress="full",
        show_progress_on=progress_display,
    )
    committed = generation.success(
        commit_result,
        inputs=[completed, history],
        outputs=list(
            dict.fromkeys(
                [
                    *result_outputs,
                    history,
                    *busy_outputs,
                    width,
                    height,
                    seed,
                    canvas_label,
                ]
            )
        ),
        api_visibility="private",
        show_progress="hidden",
    )
    for event in (preparation, generation, committed):
        event.failure(
            failed_request,
            inputs=selected,
            outputs=busy_outputs,
            api_visibility="private",
            show_progress="hidden",
        )


def launch(server_name="127.0.0.1", server_port=7860, share=False, inbrowser=True):
    colors = {
        "body_background_fill": "#f4f0e8",
        "body_text_color": "#322d28",
        "body_text_color_subdued": "#766b60",
        "block_background_fill": "#fffcf7",
        "block_border_color": "#ded6c9",
        "block_label_text_color": "#62584e",
        "block_label_background_fill": "transparent",
        "block_title_text_color": "#322d28",
        "input_background_fill": "#fffdf9",
        "input_border_color": "#ded6c9",
        "input_placeholder_color": "#94897b",
        "button_primary_background_fill": "#a94f3c",
        "button_primary_background_fill_hover": "#91412f",
        "button_primary_text_color": "#fffaf3",
        "button_secondary_background_fill": "#eee7db",
        "button_secondary_background_fill_hover": "#e4d9c9",
        "button_secondary_text_color": "#493d33",
    }
    colors_dark = {
        "body_background_fill": "#141210",
        "body_text_color": "#ebe4d8",
        "body_text_color_subdued": "#a5998c",
        "block_background_fill": "#1c1814",
        "block_border_color": "#383028",
        "block_label_text_color": "#cbbfaa",
        "block_label_background_fill": "transparent",
        "block_title_text_color": "#f5efe6",
        "input_background_fill": "#241f1a",
        "input_border_color": "#383028",
        "input_placeholder_color": "#7a6f62",
        "button_primary_background_fill": "#a94f3c",
        "button_primary_background_fill_hover": "#be5c46",
        "button_primary_text_color": "#fffaf3",
        "button_secondary_background_fill": "#241f1a",
        "button_secondary_background_fill_hover": "#342921",
        "button_secondary_text_color": "#e5b8a5",
    }
    vermilion = gr.themes.Color(
        c50="#fbf0eb",
        c100="#f3dfd5",
        c200="#e6bcaa",
        c300="#d69378",
        c400="#c56d50",
        c500="#b05a42",
        c600="#a94f3c",
        c700="#91412f",
        c800="#753529",
        c900="#5b2d24",
        c950="#361a15",
        name="vermilion",
    )
    theme = gr.themes.Base(
        primary_hue=vermilion,
        neutral_hue="stone",
        font=[
            gr.themes.Font(name)
            for name in ("Inter", "ui-sans-serif", "system-ui", "sans-serif")
        ],
    ).set(**colors, **{f"{key}_dark": value for key, value in colors_dark.items()})

    css_path = HERE / "style.css"
    css_content = css_path.read_text() if css_path.is_file() else None

    demo.queue(default_concurrency_limit=1, max_size=16).launch(
        server_name=server_name,
        server_port=server_port,
        share=share,
        inbrowser=inbrowser,
        theme=theme,
        css=css_content,
        head=THEME_TOGGLE_JS,
        footer_links=["api"],
    )
