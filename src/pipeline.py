"""Text-to-image inference with Inko, Qwen3 conditioning and the Qwen-Image VAE."""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLQwenImage
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer

from .flow.paths import resolution_time_shift, shift_timesteps
from .flow.solvers import sample_ode
from .models import Inko
from .models.dit_blocks import set_real_rope
from .utils.encode_text import encode_text
from .utils.vae_codec import decode_latents, vae_stats_from_config
from .utils.vae_codec import decode_latents, encode_image, vae_stats_from_config

MAX_IMAGE_SIZE = 1920


@dataclass
class InkoPipelineOutput:
    images: list[Image.Image]


class InkoPipeline:
    """Load a released checkpoint and generate images from English or Chinese text.

    The release's ``pipeline_config.json`` identifies its frozen text encoder,
    VAE and sampling defaults. Solver state and time features stay in FP32;
    ``torch_dtype`` controls the model forwards and VAE decode.
    """

    def __init__(self, transformer, text_encoder, tokenizer, vae, *, config):
        self.transformer = transformer.eval().requires_grad_(False)
        self.text_encoder = text_encoder.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.tokenizer.padding_side = "right"
        self.vae = vae.eval().requires_grad_(False)
        self.config = config
        self.vae_mean, self.vae_std = vae_stats_from_config(vae.config)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path,
        *,
        torch_dtype: torch.dtype = torch.float32,
        revision: str | None = None,
        local_files_only: bool = False,
        text_encoder_path: str | Path | None = None,
        vae_path: str | Path | None = None,
    ) -> "InkoPipeline":
        """Load a Hub release or a local export directory.

        ``text_encoder_path`` and ``vae_path`` can point to existing local
        copies of the frozen models. ``revision`` selects the Inko Hub revision.
        """
        directory = Path(pretrained_model_name_or_path)
        if not directory.is_dir():
            directory = Path(
                snapshot_download(
                    str(pretrained_model_name_or_path),
                    revision=revision,
                    local_files_only=local_files_only,
                    allow_patterns=[
                        "model.safetensors",
                        "transformer_config.json",
                        "pipeline_config.json",
                    ],
                )
            )
        config = json.loads((directory / "pipeline_config.json").read_text())
        text_source = str(text_encoder_path or config["text_encoder"])
        vae_source = str(vae_path or config["vae"])
        transformer = Inko.from_single_file(str(directory / "model.safetensors"))
        text_encoder = AutoModelForCausalLM.from_pretrained(
            text_source,
            torch_dtype=torch_dtype,
            attn_implementation="sdpa",
            local_files_only=local_files_only,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            text_source, local_files_only=local_files_only
        )
        vae = AutoencoderKLQwenImage.from_pretrained(
            vae_source, torch_dtype=torch_dtype, local_files_only=local_files_only
        )
        return cls(
            transformer.to(dtype=torch_dtype),
            text_encoder,
            tokenizer,
            vae,
            config=config,
        )

    @property
    def device(self) -> torch.device:
        return next(self.transformer.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.transformer.parameters()).dtype

    def to(self, device, dtype: torch.dtype | None = None) -> "InkoPipeline":
        """Move all three models together; latent statistics retain FP32."""
        device = torch.device(device)
        for model in (self.transformer, self.text_encoder, self.vae):
            model.to(device=device, dtype=dtype)
        self.vae_mean = self.vae_mean.to(device)
        self.vae_std = self.vae_std.to(device)
        set_real_rope(self.transformer, device.type == "npu")
        if (
            device.type == "cuda"
            and next(self.vae.parameters()).dtype == torch.bfloat16
        ):
            # Torch 2.9/cuDNN >=9.8 sends contiguous BF16 Conv3d to a native
            # vol2col fallback with huge temporaries. Layout alone enables cuDNN;
            # weight values, precision, and the full-image decode stay unchanged.
            torch.nn.utils.convert_conv3d_weight_memory_format(
                self.vae, torch.channels_last_3d
            )
        return self

    def _encode(self, prompts):
        text, mask, pooled = encode_text(
            prompts,
            self.text_encoder,
            self.tokenizer,
            pooling=True,
            exit_layer=self.config["text_exit_layer"],
            exit_mode="stop_at_layer",
            fast_slice=True,
        )
        # Identical prompts have no padding under the right-padding encoder.
        # Omitting an all-valid mask lets SDPA use FlashAttention, including
        # the repeated empty-negative branch of a mixed-prompt CFG batch.
        if all(prompt == prompts[0] for prompt in prompts):
            mask = None
        return text, mask, pooled

    def _predict(self, x, t, conditioning):
        text, mask, pooled = conditioning
        with torch.autocast(
            self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32
        ):
            return self.transformer(x.to(self.dtype), t, text, pooled, mask).float()

    @torch.inference_mode()
    def __call__(
        self,
        prompt: str | list[str],
        *,
        image: Image.Image | list[Image.Image] | None = None,
        mask_image: Image.Image | list[Image.Image] | None = None,
        strength: float = 1.0,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        negative_prompt: str | list[str] = "",
        generator: torch.Generator | list[torch.Generator] | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> InkoPipelineOutput:
        """Generate one image per prompt, in input order.

        Dimensions must be multiples of 16, up to 1920 on each axis.
        Dy-YaRN scaling follows the dimensions and current denoising time.
        A list of generators gives each
        image its own random stream. CPU generators make initial noise
        independent of the inference device. CFG 1 uses one conditional forward
        per step; other values also evaluate ``negative_prompt``.
        When ``image`` is provided, the generation starts at intermediate flow
        time t = 1.0 - strength, performing image editing / variation.
        When ``mask_image`` is provided alongside ``image``, unmasked regions
        remain preserved, performing inpainting.
        """
        prompts = [prompt] if isinstance(prompt, str) else prompt
        if (
            not isinstance(prompts, list)
            or not prompts
            or not all(isinstance(text, str) for text in prompts)
        ):
            raise ValueError("prompt must be a string or a nonempty list of strings")
        height = self.config["height"] if height is None else height
        width = self.config["width"] if width is None else width
        steps = (
            self.config["num_inference_steps"]
            if num_inference_steps is None
            else num_inference_steps
        )
        guidance = (
            self.config["guidance_scale"] if guidance_scale is None else guidance_scale
        )
        if any(
            type(n) is not int or not 16 <= n <= MAX_IMAGE_SIZE or n % 16
            for n in (height, width)
        ):
            raise ValueError(
                f"height and width must be multiples of 16 from 16 to {MAX_IMAGE_SIZE}"
            )
        if type(steps) is not int or steps < 1:
            raise ValueError("num_inference_steps must be a positive integer")
        if not math.isfinite(guidance) or guidance < 0:
            raise ValueError("guidance_scale must be finite and nonnegative")
        if not math.isfinite(strength) or not (0.0 < strength <= 1.0):
            raise ValueError("strength must be a finite number in (0, 1]")

        negatives = (
            [negative_prompt] * len(prompts)
            if isinstance(negative_prompt, str)
            else negative_prompt
        )
        if (
            not isinstance(negatives, list)
            or len(negatives) != len(prompts)
            or not all(isinstance(text, str) for text in negatives)
        ):
            raise ValueError(
                "negative_prompt must be a string or match the prompt list"
            )
        generators = (
            generator if isinstance(generator, list) else [generator] * len(prompts)
        )
        if len(generators) != len(prompts):
            raise ValueError("provide one generator per prompt")

        images_in = None
        if image is not None:
            if isinstance(image, Image.Image):
                images_in = [image] * len(prompts)
            elif isinstance(image, list) and len(image) == len(prompts):
                images_in = image
            else:
                raise ValueError("image must be an Image or match the prompt list")

        masks_in = None
        if mask_image is not None:
            if images_in is None:
                raise ValueError("mask_image requires image to be provided")
            if isinstance(mask_image, Image.Image):
                masks_in = [mask_image] * len(prompts)
            elif isinstance(mask_image, list) and len(mask_image) == len(prompts):
                masks_in = mask_image
            else:
                raise ValueError("mask_image must be an Image or match the prompt list")

        conditioning = self._encode(prompts)
        unconditional = self._encode(negatives) if guidance != 1 else None
        shape = (16, height // 8, width // 8)
        noise = torch.stack(
            [
                torch.randn(
                    shape,
                    dtype=torch.float32,
                    device=g.device if g is not None else "cpu",
                    generator=g,
                ).to(self.device)
                for g in generators
            ]
        )

        time_shift = resolution_time_shift(noise)
        resized_images = None
        z_data = None
        mask_latent = None

        if images_in is not None:
            resized_images = [
                img.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
                for img in images_in
            ]
            raw_latents = encode_image(resized_images, self.vae)
            z_data = (raw_latents.float().to(self.device) - self.vae_mean) / self.vae_std

        if masks_in is not None:
            mask_tensors = []
            for m in masks_in:
                m_resized = m.convert("L").resize(
                    (width // 8, height // 8), Image.Resampling.BILINEAR
                )
                arr = np.array(m_resized, dtype=np.float32) / 255.0
                mask_tensors.append(torch.from_numpy(arr))
            mask_latent = torch.stack(mask_tensors).unsqueeze(1).to(self.device)

        if images_in is None or strength >= 1.0:
            z0 = noise
            t_start = 0.0
            actual_steps = steps
        else:
            t_start = 1.0 - strength
            u_0 = torch.tensor(t_start, dtype=torch.float32)
            t_0 = shift_timesteps(u_0, noise, time_shift=time_shift).item()
            z0 = (1.0 - t_0) * noise + t_0 * z_data
            actual_steps = max(1, round(steps * strength))

        def velocity(x, t):
            conditional = self._predict(x, t, conditioning)
            if unconditional is None:
                return conditional
            empty = self._predict(x, t, unconditional)
            return empty + guidance * (conditional - empty)

        latents = sample_ode(
            velocity,
            z0,
            steps=actual_steps,
            t_start=t_start,
            t_end=1.0,
            progress_callback=progress_callback,
            mask=mask_latent,
            z_data=z_data,
            z_noise=noise,
        )
        images = decode_latents(latents * self.vae_std + self.vae_mean, self.vae)

        if masks_in is not None and resized_images is not None:
            composited = []
            for decoded_img, orig_img, m in zip(images, resized_images, masks_in):
                m_full = m.convert("L").resize((width, height), Image.Resampling.BILINEAR)
                comp = Image.composite(decoded_img, orig_img, m_full)
                composited.append(comp)
            images = composited

        return InkoPipelineOutput(images=images)
