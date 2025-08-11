# Copyright 2025 Black Forest Labs and The HuggingFace Team. All rights reserved.
# This file contains the Flux Kontext pipeline with multidiffusion support.
# https://arxiv.org/pdf/2302.08113
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import inspect
from typing import Any, Callable, Dict, List, Optional, Union
import copy
import numpy as np
import torch
import torch.nn.functional as F

from transformers import (
    CLIPImageProcessor,
    CLIPTextModel,
    CLIPTokenizer,
    CLIPVisionModelWithProjection,
    T5EncoderModel,
    T5TokenizerFast,
)

from ...image_processor import PipelineImageInput, VaeImageProcessor
from ...loaders import (
    FluxIPAdapterMixin,
    FluxLoraLoaderMixin,
    FromSingleFileMixin,
    TextualInversionLoaderMixin,
)
from ...models import AutoencoderKL, FluxTransformer2DModel
from ...schedulers import FlowMatchEulerDiscreteScheduler
from ...utils import (
    USE_PEFT_BACKEND,
    is_torch_xla_available,
    logging,
    replace_example_docstring,
    scale_lora_layers,
    unscale_lora_layers,
)
from ...utils.torch_utils import randn_tensor
from ..pipeline_utils import DiffusionPipeline
from .pipeline_output import FluxPipelineOutput


if is_torch_xla_available():
    import torch_xla.core.xla_model as xm

    XLA_AVAILABLE = True
else:
    XLA_AVAILABLE = False


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

EXAMPLE_DOC_STRING = """
    Examples:
        ```py
        >>> import torch
        >>> from diffusers import FluxKontextMultiDiffusionPipeline
        >>> from diffusers.utils import load_image

        >>> pipe = FluxKontextMultiDiffusionPipeline.from_pretrained(
        ...     "black-forest-labs/FLUX.1-Kontext-dev", torch_dtype=torch.bfloat16
        ... )
        >>> pipe.to("cuda")

        >>> image = load_image(
        ...     "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/yarn-art-pikachu.png"
        ... ).convert("RGB")
        >>> prompt = "Make Pikachu hold a sign that says 'Black Forest Labs is awesome', yarn art style, detailed, vibrant colors"
        >>> image = pipe(
        ...     image=image,
        ...     prompt=prompt,
        ...     guidance_scale=2.5,
        ...     generator=torch.Generator().manual_seed(42),
        ... ).images[0]
        >>> image.save("output.png")
        ```
"""

PREFERRED_KONTEXT_RESOLUTIONS = [
    (672, 1568),
    (688, 1504),
    (720, 1456),
    (752, 1392),
    (800, 1328),
    (832, 1248),
    (880, 1184),
    (944, 1104),
    (1024, 1024),
    (1104, 944),
    (1184, 880),
    (1248, 832),
    (1328, 800),
    (1392, 752),
    (1456, 720),
    (1504, 688),
    (1568, 672),
]


# Multidiffusion helper functions
def calculate_shift(
    image_seq_len,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    mu = image_seq_len * m + b
    return mu


# Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.retrieve_timesteps
def retrieve_timesteps(
    scheduler,
    num_inference_steps: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    timesteps: Optional[List[int]] = None,
    sigmas: Optional[List[float]] = None,
    **kwargs,
):
    r"""
    Calls the scheduler's `set_timesteps` method and retrieves timesteps from the scheduler after the call. Handles
    custom timesteps. Any kwargs will be supplied to `scheduler.set_timesteps`.

    Args:
        scheduler (`SchedulerMixin`):
            The scheduler to get timesteps from.
        num_inference_steps (`int`):
            The number of diffusion steps used when generating samples with a pre-trained model. If used, `timesteps`
            must be `None`.
        device (`str` or `torch.device`, *optional*):
            The device to which the timesteps should be moved to. If `None`, the timesteps are not moved.
        timesteps (`List[int]`, *optional*):
            Custom timesteps used to override the timestep spacing strategy of the scheduler. If `timesteps` is passed,
            `num_inference_steps` and `sigmas` must be `None`.
        sigmas (`List[float]`, *optional*):
            Custom sigmas used to override the timestep spacing strategy of the scheduler. If `sigmas` is passed,
            `num_inference_steps` and `timesteps` must be `None`.

    Returns:
        `Tuple[torch.Tensor, int]`: A tuple where the first element is the timestep schedule from the scheduler and the
        second element is the number of inference steps.
    """
    if timesteps is not None and sigmas is not None:
        raise ValueError(
            "Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values"
        )
    if timesteps is not None:
        accepts_timesteps = "timesteps" in set(
            inspect.signature(scheduler.set_timesteps).parameters.keys()
        )
        if not accepts_timesteps:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" timestep schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        accept_sigmas = "sigmas" in set(
            inspect.signature(scheduler.set_timesteps).parameters.keys()
        )
        if not accept_sigmas:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" sigmas schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps = scheduler.timesteps
    return timesteps, num_inference_steps


# Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_img2img.retrieve_latents
def retrieve_latents(
    encoder_output: torch.Tensor,
    generator: Optional[torch.Generator] = None,
    sample_mode: str = "sample",
):
    if hasattr(encoder_output, "latent_dist") and sample_mode == "sample":
        return encoder_output.latent_dist.sample(generator)
    elif hasattr(encoder_output, "latent_dist") and sample_mode == "argmax":
        return encoder_output.latent_dist.mode()
    elif hasattr(encoder_output, "latents"):
        return encoder_output.latents
    else:
        raise AttributeError("Could not access latents of provided encoder_output")


# ---------- helpers ----------
def _raised_cosine(n: int, device, dtype):
    i = torch.arange(n, device=device, dtype=dtype)
    return 0.5 - 0.5 * torch.cos(2 * np.pi * (i + 0.5) / n)


def _tile_weights_1d(n: int, lead_ov: int, trail_ov: int, device, dtype):
    w = torch.ones(n, device=device, dtype=dtype)
    if lead_ov > 0:
        w[:lead_ov] = _raised_cosine(2 * lead_ov, device, dtype)[:lead_ov]
    if trail_ov > 0:
        w[-trail_ov:] = _raised_cosine(2 * trail_ov, device, dtype)[-trail_ov:]
    return w.clamp_min(1e-3)


def _slice_wrap_width_tensor(x, r0, r1, c0, c1):
    Htot, Wtot = x.shape[-2], x.shape[-1]
    r0c, r1c = max(r0, 0), min(r1, Htot)
    c0m, c1m = c0 % Wtot, c1 % Wtot
    row = x[:, :, r0c:r1c, :]
    if c0m < c1m and (c1 - c0) <= Wtot:
        return row[:, :, :, c0m:c1m]
    left = row[:, :, :, c0m:]
    right = row[:, :, :, :c1m]
    return torch.cat([left, right], dim=-1)


def _add_with_wrap(dst, src, r0, r1, c0, c1):
    Htot, Wtot = dst.shape[-2], dst.shape[-1]
    r0c, r1c = max(r0, 0), min(r1, Htot)
    c0m, c1m = c0 % Wtot, c1 % Wtot
    if c0m < c1m and (c1 - c0) <= Wtot:
        dst[:, :, r0c:r1c, c0m:c1m] += src
    else:
        w1 = Wtot - c0m
        dst[:, :, r0c:r1c, c0m:] += src[:, :, :, :w1]
        dst[:, :, r0c:r1c, :c1m] += src[:, :, :, w1:]


def _slice_wrap_width_patches(arr, px0, px1):
    Hp, Wp = arr.shape[0], arr.shape[1]
    px0m, px1m = px0 % Wp, px1 % Wp
    if px0m < px1m and (px1 - px0) <= Wp:
        return arr[:, px0m:px1m, :]
    left = arr[:, px0m:, :]
    right = arr[:, :px1m, :]
    return torch.cat([left, right], dim=1)


def _rescale_noise_cfg(noise_cfg, noise_text, rescale: float):
    if rescale <= 0.0:
        return noise_cfg
    dims = tuple(range(1, noise_cfg.ndim))
    std_text = noise_text.std(dim=dims, keepdim=True)
    std_cfg = noise_cfg.std(dim=dims, keepdim=True)
    eps = 1e-6
    return (
        noise_cfg * (1.0 - rescale) + noise_cfg * (std_text / (std_cfg + eps)) * rescale
    )


class FluxKontextMultiDiffusionPipeline(
    DiffusionPipeline,
    FluxLoraLoaderMixin,
    FromSingleFileMixin,
    TextualInversionLoaderMixin,
    FluxIPAdapterMixin,
):
    r"""
    The Flux Kontext pipeline for image-to-image and text-to-image generation with multidiffusion support.

    This pipeline extends the standard Flux Kontext pipeline with multidiffusion capabilities, allowing
    for high-resolution image generation by processing the image in tiles and fusing the results.

    Reference: https://bfl.ai/announcements/flux-1-kontext-dev

    Args:
        transformer ([`FluxTransformer2DModel`]):
            Conditional Transformer (MMDiT) architecture to denoise the encoded image latents.
        scheduler ([`FlowMatchEulerDiscreteScheduler`]):
            A scheduler to be used in combination with `transformer` to denoise the encoded image latents.
        vae ([`AutoencoderKL`]):
            Variational Auto-Encoder (VAE) Model to encode and decode images to and from latent representations.
        text_encoder ([`CLIPTextModel`]):
            [CLIP](https://huggingface.co/docs/transformers/model_doc/clip#transformers.CLIPTextModel), specifically
            the [clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) variant.
        text_encoder_2 ([`T5EncoderModel`]):
            [T5](https://huggingface.co/docs/transformers/en/model_doc/t5#transformers.T5EncoderModel), specifically
            the [google/t5-v1_1-xxl](https://huggingface.co/google/t5-v1_1-xxl) variant.
        tokenizer (`CLIPTokenizer`):
            Tokenizer of class
            [CLIPTokenizer](https://huggingface.co/docs/transformers/en/model_doc/clip#transformers.CLIPTokenizer).
        tokenizer_2 (`T5TokenizerFast`):
            Second Tokenizer of class
            [T5TokenizerFast](https://huggingface.co/docs/transformers/en/model_doc/t5#transformers.T5TokenizerFast).
    """

    model_cpu_offload_seq = (
        "text_encoder->text_encoder_2->image_encoder->transformer->vae"
    )
    _optional_components = ["image_encoder", "feature_extractor"]
    _callback_tensor_inputs = ["latents", "prompt_embeds"]

    def __init__(
        self,
        scheduler: FlowMatchEulerDiscreteScheduler,
        vae: AutoencoderKL,
        text_encoder: CLIPTextModel,
        tokenizer: CLIPTokenizer,
        text_encoder_2: T5EncoderModel,
        tokenizer_2: T5TokenizerFast,
        transformer: FluxTransformer2DModel,
        image_encoder: CLIPVisionModelWithProjection = None,
        feature_extractor: CLIPImageProcessor = None,
    ):
        super().__init__()

        self.register_modules(
            vae=vae,
            text_encoder=text_encoder,
            text_encoder_2=text_encoder_2,
            tokenizer=tokenizer,
            tokenizer_2=tokenizer_2,
            transformer=transformer,
            scheduler=scheduler,
            image_encoder=image_encoder,
            feature_extractor=feature_extractor,
        )
        self.vae_scale_factor = (
            2 ** (len(self.vae.config.block_out_channels) - 1)
            if getattr(self, "vae", None)
            else 8
        )
        # Flux latents are turned into 2x2 patches and packed. This means the latent width and height has to be divisible
        # by the patch size. So the vae scale factor is multiplied by the patch size to account for this
        self.latent_channels = (
            self.vae.config.latent_channels if getattr(self, "vae", None) else 16
        )
        self.image_processor = VaeImageProcessor(
            vae_scale_factor=self.vae_scale_factor * 2
        )
        self.tokenizer_max_length = (
            self.tokenizer.model_max_length
            if hasattr(self, "tokenizer") and self.tokenizer is not None
            else 77
        )
        self.default_sample_size = 128

    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline._get_t5_prompt_embeds
    def _get_t5_prompt_embeds(
        self,
        prompt: Union[str, List[str]] = None,
        num_images_per_prompt: int = 1,
        max_sequence_length: int = 512,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        device = device or self._execution_device
        dtype = dtype or self.text_encoder.dtype

        prompt = [prompt] if isinstance(prompt, str) else prompt
        batch_size = len(prompt)

        if isinstance(self, TextualInversionLoaderMixin):
            prompt = self.maybe_convert_prompt(prompt, self.tokenizer_2)

        text_inputs = self.tokenizer_2(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            return_length=False,
            return_overflowing_tokens=False,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids
        untruncated_ids = self.tokenizer_2(
            prompt, padding="longest", return_tensors="pt"
        ).input_ids

        if untruncated_ids.shape[-1] >= text_input_ids.shape[-1] and not torch.equal(
            text_input_ids, untruncated_ids
        ):
            removed_text = self.tokenizer_2.batch_decode(
                untruncated_ids[:, self.tokenizer_max_length - 1 : -1]
            )
            logger.warning(
                "The following part of your input was truncated because `max_sequence_length` is set to "
                f" {max_sequence_length} tokens: {removed_text}"
            )

        prompt_embeds = self.text_encoder_2(
            text_input_ids.to(device), output_hidden_states=False
        )[0]

        dtype = self.text_encoder_2.dtype
        prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)

        _, seq_len, _ = prompt_embeds.shape

        # duplicate text embeddings and attention mask for each generation per prompt, using mps friendly method
        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(
            batch_size * num_images_per_prompt, seq_len, -1
        )

        return prompt_embeds

    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline._get_clip_prompt_embeds
    def _get_clip_prompt_embeds(
        self,
        prompt: Union[str, List[str]],
        num_images_per_prompt: int = 1,
        device: Optional[torch.device] = None,
    ):
        device = device or self._execution_device

        prompt = [prompt] if isinstance(prompt, str) else prompt
        batch_size = len(prompt)

        if isinstance(self, TextualInversionLoaderMixin):
            prompt = self.maybe_convert_prompt(prompt, self.tokenizer)

        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer_max_length,
            truncation=True,
            return_overflowing_tokens=False,
            return_length=False,
            return_tensors="pt",
        )

        text_input_ids = text_inputs.input_ids
        untruncated_ids = self.tokenizer(
            prompt, padding="longest", return_tensors="pt"
        ).input_ids
        if untruncated_ids.shape[-1] >= text_input_ids.shape[-1] and not torch.equal(
            text_input_ids, untruncated_ids
        ):
            removed_text = self.tokenizer.batch_decode(
                untruncated_ids[:, self.tokenizer_max_length - 1 : -1]
            )
            logger.warning(
                "The following part of your input was truncated because CLIP can only handle sequences up to"
                f" {self.tokenizer_max_length} tokens: {removed_text}"
            )
        prompt_embeds = self.text_encoder(
            text_input_ids.to(device), output_hidden_states=False
        )

        # Use pooled output of CLIPTextModel
        prompt_embeds = prompt_embeds.pooler_output
        prompt_embeds = prompt_embeds.to(dtype=self.text_encoder.dtype, device=device)

        # duplicate text embeddings for each generation per prompt, using mps friendly method
        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt)
        prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, -1)

        return prompt_embeds

    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline.encode_prompt
    def encode_prompt(
        self,
        prompt: Union[str, List[str]],
        prompt_2: Optional[Union[str, List[str]]] = None,
        device: Optional[torch.device] = None,
        num_images_per_prompt: int = 1,
        prompt_embeds: Optional[torch.FloatTensor] = None,
        pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
        max_sequence_length: int = 512,
        lora_scale: Optional[float] = None,
    ):
        r"""

        Args:
            prompt (`str` or `List[str]`, *optional*):
                prompt to be encoded
            prompt_2 (`str` or `List[str]`, *optional*):
                The prompt or prompts to be sent to the `tokenizer_2` and `text_encoder_2`. If not defined, `prompt` is
                used in all text-encoders
            device: (`torch.device`):
                torch device
            num_images_per_prompt (`int`):
                number of images that should be generated per prompt
            prompt_embeds (`torch.FloatTensor`, *optional*):
                Pre-generated text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting. If not
                provided, text embeddings will be generated from `prompt` input argument.
            pooled_prompt_embeds (`torch.FloatTensor`, *optional*):
                Pre-generated pooled text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting.
                If not provided, pooled text embeddings will be generated from `prompt` input argument.
            lora_scale (`float`, *optional*):
                A lora scale that will be applied to all LoRA layers of the text encoder if LoRA layers are loaded.
        """
        device = device or self._execution_device

        # set lora scale so that monkey patched LoRA
        # function of text encoder can correctly access it
        if lora_scale is not None and isinstance(self, FluxLoraLoaderMixin):
            self._lora_scale = lora_scale

            # dynamically adjust the LoRA scale
            if self.text_encoder is not None and USE_PEFT_BACKEND:
                scale_lora_layers(self.text_encoder, lora_scale)
            if self.text_encoder_2 is not None and USE_PEFT_BACKEND:
                scale_lora_layers(self.text_encoder_2, lora_scale)

        prompt = [prompt] if isinstance(prompt, str) else prompt

        if prompt_embeds is None:
            prompt_2 = prompt_2 or prompt
            prompt_2 = [prompt_2] if isinstance(prompt_2, str) else prompt_2

            # We only use the pooled prompt output from the CLIPTextModel
            pooled_prompt_embeds = self._get_clip_prompt_embeds(
                prompt=prompt,
                device=device,
                num_images_per_prompt=num_images_per_prompt,
            )
            prompt_embeds = self._get_t5_prompt_embeds(
                prompt=prompt_2,
                num_images_per_prompt=num_images_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
            )

        if self.text_encoder is not None:
            if isinstance(self, FluxLoraLoaderMixin) and USE_PEFT_BACKEND:
                # Retrieve the original scale by scaling back the LoRA layers
                unscale_lora_layers(self.text_encoder, lora_scale)

        if self.text_encoder_2 is not None:
            if isinstance(self, FluxLoraLoaderMixin) and USE_PEFT_BACKEND:
                # Retrieve the original scale by scaling back the LoRA layers
                unscale_lora_layers(self.text_encoder_2, lora_scale)

        dtype = (
            self.text_encoder.dtype
            if self.text_encoder is not None
            else self.transformer.dtype
        )
        text_ids = torch.zeros(prompt_embeds.shape[1], 3).to(device=device, dtype=dtype)

        return prompt_embeds, pooled_prompt_embeds, text_ids

    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline.encode_image
    def encode_image(self, image, device, num_images_per_prompt):
        dtype = next(self.image_encoder.parameters()).dtype

        if not isinstance(image, torch.Tensor):
            image = self.feature_extractor(image, return_tensors="pt").pixel_values

        image = image.to(device=device, dtype=dtype)
        image_embeds = self.image_encoder(image).image_embeds
        image_embeds = image_embeds.repeat_interleave(num_images_per_prompt, dim=0)
        return image_embeds

    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline.prepare_ip_adapter_image_embeds
    def prepare_ip_adapter_image_embeds(
        self, ip_adapter_image, ip_adapter_image_embeds, device, num_images_per_prompt
    ):
        image_embeds = []
        if ip_adapter_image_embeds is None:
            if not isinstance(ip_adapter_image, list):
                ip_adapter_image = [ip_adapter_image]

            if (
                len(ip_adapter_image)
                != self.transformer.encoder_hid_proj.num_ip_adapters
            ):
                raise ValueError(
                    f"`ip_adapter_image` must have same length as the number of IP Adapters. Got {len(ip_adapter_image)} images and {self.transformer.encoder_hid_proj.num_ip_adapters} IP Adapters."
                )

            for single_ip_adapter_image in ip_adapter_image:
                single_image_embeds = self.encode_image(
                    single_ip_adapter_image, device, 1
                )
                image_embeds.append(single_image_embeds[None, :])
        else:
            if not isinstance(ip_adapter_image_embeds, list):
                ip_adapter_image_embeds = [ip_adapter_image_embeds]

            if (
                len(ip_adapter_image_embeds)
                != self.transformer.encoder_hid_proj.num_ip_adapters
            ):
                raise ValueError(
                    f"`ip_adapter_image_embeds` must have same length as the number of IP Adapters. Got {len(ip_adapter_image_embeds)} image embeds and {self.transformer.encoder_hid_proj.num_ip_adapters} IP Adapters."
                )

            for single_image_embeds in ip_adapter_image_embeds:
                image_embeds.append(single_image_embeds)

        ip_adapter_image_embeds = []
        for single_image_embeds in image_embeds:
            single_image_embeds = torch.cat(
                [single_image_embeds] * num_images_per_prompt, dim=0
            )
            single_image_embeds = single_image_embeds.to(device=device)
            ip_adapter_image_embeds.append(single_image_embeds)

        return ip_adapter_image_embeds

    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline.check_inputs
    def check_inputs(
        self,
        prompt,
        prompt_2,
        height,
        width,
        negative_prompt=None,
        negative_prompt_2=None,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        pooled_prompt_embeds=None,
        negative_pooled_prompt_embeds=None,
        callback_on_step_end_tensor_inputs=None,
        max_sequence_length=None,
    ):
        if (
            height % (self.vae_scale_factor * 2) != 0
            or width % (self.vae_scale_factor * 2) != 0
        ):
            logger.warning(
                f"`height` and `width` have to be divisible by {self.vae_scale_factor * 2} but are {height} and {width}. Dimensions will be resized accordingly"
            )

        if callback_on_step_end_tensor_inputs is not None and not all(
            k in self._callback_tensor_inputs
            for k in callback_on_step_end_tensor_inputs
        ):
            raise ValueError(
                f"`callback_on_step_end_tensor_inputs` has to be in {self._callback_tensor_inputs}, but found {[k for k in callback_on_step_end_tensor_inputs if k not in self._callback_tensor_inputs]}"
            )

        if prompt is not None and prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `prompt`: {prompt} and `prompt_embeds`: {prompt_embeds}. Please make sure to"
                " only forward one of the two."
            )
        elif prompt_2 is not None and prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `prompt_2`: {prompt_2} and `prompt_embeds`: {prompt_embeds}. Please make sure to"
                " only forward one of the two."
            )
        elif prompt is None and prompt_embeds is None:
            raise ValueError(
                "Provide either `prompt` or `prompt_embeds`. Cannot leave both `prompt` and `prompt_embeds` undefined."
            )
        elif prompt is not None and (
            not isinstance(prompt, str) and not isinstance(prompt, list)
        ):
            raise ValueError(
                f"`prompt` has to be of type `str` or `list` but is {type(prompt)}"
            )
        elif prompt_2 is not None and (
            not isinstance(prompt_2, str) and not isinstance(prompt_2, list)
        ):
            raise ValueError(
                f"`prompt_2` has to be of type `str` or `list` but is {type(prompt_2)}"
            )

        if negative_prompt is not None and negative_prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `negative_prompt`: {negative_prompt} and `negative_prompt_embeds`:"
                f" {negative_prompt_embeds}. Please make sure to only forward one of the two."
            )
        elif negative_prompt_2 is not None and negative_prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `negative_prompt_2`: {negative_prompt_2} and `negative_prompt_embeds`:"
                f" {negative_prompt_embeds}. Please make sure to only forward one of the two."
            )

        if prompt_embeds is not None and pooled_prompt_embeds is None:
            raise ValueError(
                "If `prompt_embeds` are provided, `pooled_prompt_embeds` also have to be passed. Make sure to generate `pooled_prompt_embeds` from the same text encoder that was used to generate `prompt_embeds`."
            )
        if negative_prompt_embeds is not None and negative_pooled_prompt_embeds is None:
            raise ValueError(
                "If `negative_prompt_embeds` are provided, `negative_pooled_prompt_embeds` also have to be passed. Make sure to generate `negative_pooled_prompt_embeds` from the same text encoder that was used to generate `negative_prompt_embeds`."
            )

        if max_sequence_length is not None and max_sequence_length > 512:
            raise ValueError(
                f"`max_sequence_length` cannot be greater than 512 but is {max_sequence_length}"
            )

    @staticmethod
    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline._prepare_latent_image_ids
    def _prepare_latent_image_ids(batch_size, height, width, device, dtype):
        latent_image_ids = torch.zeros(height, width, 3)
        latent_image_ids[..., 1] = (
            latent_image_ids[..., 1] + torch.arange(height)[:, None]
        )
        latent_image_ids[..., 2] = (
            latent_image_ids[..., 2] + torch.arange(width)[None, :]
        )

        latent_image_id_height, latent_image_id_width, latent_image_id_channels = (
            latent_image_ids.shape
        )

        latent_image_ids = latent_image_ids.reshape(
            latent_image_id_height * latent_image_id_width, latent_image_id_channels
        )

        return latent_image_ids.to(device=device, dtype=dtype)

    @staticmethod
    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline._pack_latents
    def _pack_latents(latents, batch_size, num_channels_latents, height, width):
        latents = latents.view(
            batch_size, num_channels_latents, height // 2, 2, width // 2, 2
        )
        latents = latents.permute(0, 2, 4, 1, 3, 5)
        latents = latents.reshape(
            batch_size, (height // 2) * (width // 2), num_channels_latents * 4
        )

        return latents

    @staticmethod
    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline._unpack_latents
    def _unpack_latents(latents, height, width, vae_scale_factor):
        batch_size, num_patches, channels = latents.shape

        # VAE applies 8x compression on images but we must also account for packing which requires
        # latent height and width to be divisible by 2.
        height = 2 * (int(height) // (vae_scale_factor * 2))
        width = 2 * (int(width) // (vae_scale_factor * 2))

        latents = latents.view(batch_size, height // 2, width // 2, channels // 4, 2, 2)
        latents = latents.permute(0, 3, 1, 4, 2, 5)

        latents = latents.reshape(batch_size, channels // (2 * 2), height, width)

        return latents

    def _encode_vae_image(self, image: torch.Tensor, generator: torch.Generator):
        if isinstance(generator, list):
            image_latents = [
                retrieve_latents(
                    self.vae.encode(image[i : i + 1]),
                    generator=generator[i],
                    sample_mode="argmax",
                )
                for i in range(image.shape[0])
            ]
            image_latents = torch.cat(image_latents, dim=0)
        else:
            image_latents = retrieve_latents(
                self.vae.encode(image), generator=generator, sample_mode="argmax"
            )

        image_latents = (
            image_latents - self.vae.config.shift_factor
        ) * self.vae.config.scaling_factor

        return image_latents

    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline.enable_vae_slicing
    def enable_vae_slicing(self):
        r"""
        Enable sliced VAE decoding. When this option is enabled, the VAE will split the input tensor in slices to
        compute decoding in several steps. This is useful to save some memory and allow larger batch sizes.
        """
        self.vae.enable_slicing()

    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline.disable_vae_slicing
    def disable_vae_slicing(self):
        r"""
        Disable sliced VAE decoding. If `enable_vae_slicing` was previously enabled, this method will go back to
        computing decoding in one step.
        """
        self.vae.disable_slicing()

    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline.enable_vae_tiling
    def enable_vae_tiling(self):
        r"""
        Enable tiled VAE decoding. When this option is enabled, the VAE will split the input tensor into tiles to
        compute decoding and encoding in several steps. This is useful for saving a large amount of memory and to allow
        processing larger images.
        """
        self.vae.enable_tiling()

    # Copied from diffusers.pipelines.flux.pipeline_flux.FluxPipeline.disable_vae_tiling
    def disable_vae_tiling(self):
        r"""
        Disable tiled VAE decoding. If `enable_vae_tiling` was previously enabled, this method will go back to
        computing decoding in one step.
        """
        self.vae.disable_tiling()

    # ---------------------------
    # MultiDiffusion helper methods
    # ---------------------------
    def _raised_cosine(
        self, n: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        i = torch.arange(n, device=device, dtype=dtype)
        return 0.5 - 0.5 * torch.cos(2 * np.pi * (i + 0.5) / n)

    def _tile_weights_1d(
        self,
        n: int,
        lead_ov: int,
        trail_ov: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        w = torch.ones(n, device=device, dtype=dtype)
        if lead_ov > 0:
            w[:lead_ov] = self._raised_cosine(2 * lead_ov, device, dtype)[:lead_ov]
        if trail_ov > 0:
            w[-trail_ov:] = self._raised_cosine(2 * trail_ov, device, dtype)[-trail_ov:]
        return w.clamp_min(1e-3)

    def _slice_wrap_width_tensor(
        self, x: torch.Tensor, r0: int, r1: int, c0: int, c1: int
    ) -> torch.Tensor:
        Htot, Wtot = x.shape[-2], x.shape[-1]
        r0c, r1c = max(r0, 0), min(r1, Htot)
        c0m, c1m = c0 % Wtot, c1 % Wtot
        row = x[:, :, r0c:r1c, :]
        if c0m < c1m and (c1 - c0) <= Wtot:
            return row[:, :, :, c0m:c1m]
        left = row[:, :, :, c0m:]
        right = row[:, :, :, :c1m]
        return torch.cat([left, right], dim=-1)

    def _add_with_wrap(
        self, dst: torch.Tensor, src: torch.Tensor, r0: int, r1: int, c0: int, c1: int
    ) -> None:
        Htot, Wtot = dst.shape[-2], dst.shape[-1]
        r0c, r1c = max(r0, 0), min(r1, Htot)
        c0m, c1m = c0 % Wtot, c1 % Wtot
        if c0m < c1m and (c1 - c0) <= Wtot:
            dst[:, :, r0c:r1c, c0m:c1m] += src
        else:
            w1 = Wtot - c0m
            dst[:, :, r0c:r1c, c0m:] += src[:, :, :, :w1]
            dst[:, :, r0c:r1c, :c1m] += src[:, :, :, w1:]

    def _slice_wrap_width_patches(
        self, arr: torch.Tensor, px0: int, px1: int
    ) -> torch.Tensor:
        Hp, Wp = arr.shape[0], arr.shape[1]
        px0m, px1m = px0 % Wp, px1 % Wp
        if px0m < px1m and (px1 - px0) <= Wp:
            return arr[:, px0m:px1m, :]
        left = arr[:, px0m:, :]
        right = arr[:, :px1m, :]
        return torch.cat([left, right], dim=1)

    def _rescale_noise_cfg(
        self, noise_cfg: torch.Tensor, noise_text: torch.Tensor, rescale: float
    ) -> torch.Tensor:
        if rescale <= 0.0:
            return noise_cfg
        dims = tuple(range(1, noise_cfg.ndim))
        std_text = noise_text.std(dim=dims, keepdim=True)
        std_cfg = noise_cfg.std(dim=dims, keepdim=True)
        eps = 1e-6
        return (
            noise_cfg * (1.0 - rescale)
            + noise_cfg * (std_text / (std_cfg + eps)) * rescale
        )

    def prepare_latents(
        self,
        image: Optional[torch.Tensor],
        batch_size: int,
        num_channels_latents: int,
        height: int,
        width: int,
        dtype: torch.dtype,
        device: torch.device,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
    ):
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        # VAE applies 8x compression on images but we must also account for packing which requires
        # latent height and width to be divisible by 2.
        height = 2 * (int(height) // (self.vae_scale_factor * 2))
        width = 2 * (int(width) // (self.vae_scale_factor * 2))
        shape = (batch_size, num_channels_latents, height, width)

        image_latents = image_ids = None
        if image is not None:
            image = image.to(device=device, dtype=dtype)
            if image.shape[1] != self.latent_channels:
                image_latents = self._encode_vae_image(image=image, generator=generator)
            else:
                image_latents = image
            if (
                batch_size > image_latents.shape[0]
                and batch_size % image_latents.shape[0] == 0
            ):
                # expand init_latents for batch_size
                additional_image_per_prompt = batch_size // image_latents.shape[0]
                image_latents = torch.cat(
                    [image_latents] * additional_image_per_prompt, dim=0
                )
            elif (
                batch_size > image_latents.shape[0]
                and batch_size % image_latents.shape[0] != 0
            ):
                raise ValueError(
                    f"Cannot duplicate `image` of batch size {image_latents.shape[0]} to {batch_size} text prompts."
                )
            else:
                image_latents = torch.cat([image_latents], dim=0)

            image_latent_height, image_latent_width = image_latents.shape[2:]
            image_latents = self._pack_latents(
                image_latents,
                batch_size,
                num_channels_latents,
                image_latent_height,
                image_latent_width,
            )
            image_ids = self._prepare_latent_image_ids(
                batch_size,
                image_latent_height // 2,
                image_latent_width // 2,
                device,
                dtype,
            )
            # image ids are the same as latent ids with the first dimension set to 1 instead of 0
            image_ids[..., 0] = 1

        latent_ids = self._prepare_latent_image_ids(
            batch_size, height // 2, width // 2, device, dtype
        )

        if latents is None:
            latents = randn_tensor(
                shape, generator=generator, device=device, dtype=dtype
            )
            latents = self._pack_latents(
                latents, batch_size, num_channels_latents, height, width
            )
        else:
            latents = latents.to(device=device, dtype=dtype)

        return latents, image_latents, latent_ids, image_ids

    @property
    def guidance_scale(self):
        return self._guidance_scale

    @property
    def joint_attention_kwargs(self):
        return self._joint_attention_kwargs

    @property
    def num_timesteps(self):
        return self._num_timesteps

    @property
    def current_timestep(self):
        return self._current_timestep

    @property
    def interrupt(self):
        return self._interrupt

    def __call__(
    self,
    image: Optional[PipelineImageInput] = None,
    prompt: Union[str, List[str]] = None,
    prompt_2: Optional[Union[str, List[str]]] = None,
    negative_prompt: Union[str, List[str]] = None,
    negative_prompt_2: Optional[Union[str, List[str]]] = None,
    true_cfg_scale: float = 1.0,
    height: Optional[int] = None,
    width: Optional[int] = None,
    num_inference_steps: int = 28,
    sigmas: Optional[List[float]] = None,
    guidance_scale: float = 3.5,
    num_images_per_prompt: Optional[int] = 1,
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    latents: Optional[torch.FloatTensor] = None,
    prompt_embeds: Optional[torch.FloatTensor] = None,
    pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
    ip_adapter_image: Optional[PipelineImageInput] = None,
    ip_adapter_image_embeds: Optional[List[torch.Tensor]] = None,
    negative_ip_adapter_image: Optional[PipelineImageInput] = None,
    negative_ip_adapter_image_embeds: Optional[List[torch.Tensor]] = None,
    negative_prompt_embeds: Optional[torch.FloatTensor] = None,
    negative_pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
    output_type: Optional[str] = "pil",
    return_dict: bool = True,
    joint_attention_kwargs: Optional[Dict[str, Any]] = None,
    callback_on_step_end: Optional[Callable[[int, int, Dict], None]] = None,
    callback_on_step_end_tensor_inputs: List[str] = ["latents"],
    max_sequence_length: int = 512,
    max_area: int = 1024**2,
    _auto_resize: bool = False,
    # tiling knobs
    rows: int = 2,
    cols: int = 3,
    overlap: int = 8,                # even; latent pixels
    circular_padding: bool = False,
    shuffle_tiles: bool = False,
    guidance_rescale: float = 0.0,
    s_churn: float = 0.0,
    s_noise: float = 1.0,
    ):
        # ---------- sizing ----------
        height = height or self.default_sample_size * self.vae_scale_factor
        width = width or self.default_sample_size * self.vae_scale_factor

        original_height, original_width = height, width
        aspect_ratio = width / height
        width = round((max_area * aspect_ratio) ** 0.5)
        height = round((max_area / aspect_ratio) ** 0.5)

        multiple_of = self.vae_scale_factor * 2
        width = width // multiple_of * multiple_of
        height = height // multiple_of * multiple_of

        if height != original_height or width != original_width:
            logger.warning(f"Generation `height` and `width` have been adjusted to {height}x{width}.")

        # ---------- input checks ----------
        self.check_inputs(
            prompt, prompt_2, height, width,
            negative_prompt=negative_prompt, negative_prompt_2=negative_prompt_2,
            prompt_embeds=prompt_embeds, negative_prompt_embeds=negative_prompt_embeds,
            pooled_prompt_embeds=pooled_prompt_embeds, negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
            callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
            max_sequence_length=max_sequence_length,
        )

        self._guidance_scale = guidance_scale
        self._joint_attention_kwargs = joint_attention_kwargs
        self._current_timestep = None
        self._interrupt = False

        # ---------- batch/device ----------
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]
        device = self._execution_device

        lora_scale = (self.joint_attention_kwargs.get("scale", None) if self.joint_attention_kwargs is not None else None)
        has_neg = negative_prompt is not None or (
            negative_prompt_embeds is not None and negative_pooled_prompt_embeds is not None
        )
        do_true_cfg = true_cfg_scale > 1 and has_neg

        prompt_embeds, pooled_prompt_embeds, text_ids = self.encode_prompt(
            prompt=prompt, prompt_2=prompt_2, prompt_embeds=prompt_embeds, pooled_prompt_embeds=pooled_prompt_embeds,
            device=device, num_images_per_prompt=num_images_per_prompt, max_sequence_length=max_sequence_length,
            lora_scale=lora_scale,
        )
        if do_true_cfg:
            negative_prompt_embeds, negative_pooled_prompt_embeds, negative_text_ids = self.encode_prompt(
                prompt=negative_prompt, prompt_2=negative_prompt_2,
                prompt_embeds=negative_prompt_embeds, pooled_prompt_embeds=negative_pooled_prompt_embeds,
                device=device, num_images_per_prompt=num_images_per_prompt, max_sequence_length=max_sequence_length,
                lora_scale=lora_scale,
            )

        # ---------- img2img preprocess ----------
        if image is not None and not (isinstance(image, torch.Tensor) and image.size(1) == self.latent_channels):
            img = image[0] if isinstance(image, list) else image
            image_height, image_width = self.image_processor.get_default_height_width(img)
            if _auto_resize:
                ar = image_width / image_height
                _, image_width, image_height = min(
                    (abs(ar - w / h), w, h) for w, h in PREFERRED_KONTEXT_RESOLUTIONS
                )
            image_width = image_width // multiple_of * multiple_of
            image_height = image_height // multiple_of * multiple_of
            print(f"new image_height: {image_height}, image_width: {image_width} vae_scale_factor: {self.vae_scale_factor}")
            image = self.image_processor.resize(image, image_height, image_width)
            image = self.image_processor.preprocess(image, image_height, image_width)

        if image is not None:
            height, width = image_height, image_width
            max_area = height * width

        # ---------- latents ----------
        num_channels_latents = self.transformer.config.in_channels // 4
        latents, image_latents, latent_ids, image_ids = self.prepare_latents(
            image, batch_size * num_images_per_prompt, num_channels_latents,
            height, width, prompt_embeds.dtype, device, generator, latents,
        )
        if image_ids is not None:
            latent_ids = torch.cat([latent_ids, image_ids], dim=0)

        # ---------- global timesteps (for progress bar only) ----------
        sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps) if sigmas is None else sigmas
        image_seq_len = latents.shape[1]  # tokens for the full image (no img2img doubling)
        print(f"image_seq_len: {image_seq_len}")
        mu_global = calculate_shift(
            image_seq_len,
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 1.15),
        )
        # Configure the main scheduler once (progress loop count)
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler, num_inference_steps, device, sigmas=sigmas, mu=mu_global
        )
        num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
        self._num_timesteps = len(timesteps)

        # ---------- guidance embeds ----------
        if self.transformer.config.guidance_embeds:
            guidance = torch.full([1], guidance_scale, device=device, dtype=torch.float32).expand(latents.shape[0])
        else:
            guidance = None

        # ---------- IP-Adapter (fix H/W) ----------
        if (ip_adapter_image is not None or ip_adapter_image_embeds is not None) and (
            negative_ip_adapter_image is None and negative_ip_adapter_image_embeds is None
        ):
            neg_img = np.zeros((height, width, 3), dtype=np.uint8)
            negative_ip_adapter_image = [neg_img] * self.transformer.encoder_hid_proj.num_ip_adapters
        elif (ip_adapter_image is None and ip_adapter_image_embeds is None) and (
            negative_ip_adapter_image is not None or negative_ip_adapter_image_embeds is not None
        ):
            pos_img = np.zeros((height, width, 3), dtype=np.uint8)
            ip_adapter_image = [pos_img] * self.transformer.encoder_hid_proj.num_ip_adapters

        if self.joint_attention_kwargs is None:
            self._joint_attention_kwargs = {}

        image_embeds = None
        negative_image_embeds = None
        if ip_adapter_image is not None or ip_adapter_image_embeds is not None:
            image_embeds = self.prepare_ip_adapter_image_embeds(
                ip_adapter_image, ip_adapter_image_embeds, device, batch_size * num_images_per_prompt
            )
        if negative_ip_adapter_image is not None or negative_ip_adapter_image_embeds is not None:
            negative_image_embeds = self.prepare_ip_adapter_image_embeds(
                negative_ip_adapter_image, negative_ip_adapter_image_embeds, device, batch_size * num_images_per_prompt
            )

        # ---------------------------
        # 6) MultiDiffusion setup
        # ---------------------------
        lat_unpk0 = self._unpack_latents(latents, height, width, self.vae_scale_factor)

        # optional align img latents
        if image_latents is not None:
            _img_h = image_height if "image_height" in locals() else height
            _img_w = image_width  if "image_width"  in locals() else width
            img_unpk0 = self._unpack_latents(image_latents, _img_h, _img_w, self.vae_scale_factor)
        else:
            img_unpk0 = None

        B, C, H, W = lat_unpk0.shape
        if img_unpk0 is not None and (img_unpk0.shape[-2] != H or img_unpk0.shape[-1] != W):
            img_unpk0 = F.interpolate(img_unpk0, size=(H, W), mode="bicubic", align_corners=False)

        # patch grid (packing is 2x2)
        assert H % 2 == 0 and W % 2 == 0, "H and W must be even."
        Hp, Wp = H // 2, W // 2

        # even overlap
        ov = int(max(0, overlap))
        if ov % 2 != 0:
            ov -= 1
            ov = max(ov, 0)

        ph = Hp // rows
        pw = Wp // cols

        # global ID planes on patch grid
        full_latent_ids = self._prepare_latent_image_ids(B, Hp, Wp, device=latents.device, dtype=latents.dtype).view(Hp, Wp, 3)
        full_image_ids = None
        if img_unpk0 is not None:
            full_image_ids = self._prepare_latent_image_ids(B, Hp, Wp, device=latents.device, dtype=latents.dtype).view(Hp, Wp, 3)
            full_image_ids[..., 0] = 1

        # Build tiles on patch grid, and precompute overlapped bounds + per-tile scheduler with μ(tile)
        tiles = []
        tile_infos = []
        tile_schedulers = []
        tile_timesteps = []  # list per tile, each a tensor of shape [num_inference_steps]

        # class ctor for fresh schedulers
        SchedulerCls = type(self.scheduler)

        for r in range(rows):
            py0 = r * ph
            py1 = (r + 1) * ph if r < rows - 1 else Hp
            for c in range(cols):
                px0 = c * pw
                px1 = (c + 1) * pw if c < cols - 1 else Wp
                tiles.append((py0, py1, px0, px1))

                # convert to latent-pixel core
                r0, r1 = py0 * 2, py1 * 2
                c0, c1 = px0 * 2, px1 * 2

                # add overlap
                r0o = max(r0 - ov, 0)
                r1o = min(r1 + ov, H)
                if circular_padding:
                    c0o = c0 - ov
                    c1o = c1 + ov
                else:
                    c0o = max(c0 - ov, 0)
                    c1o = min(c1 + ov, W)

                # latent tile size (with overlap)
                tile_lat_h = (r1o - r0o)
                tile_lat_w = (c1o - c0o)
                assert tile_lat_h % 2 == 0 and tile_lat_w % 2 == 0, "tile latent H/W must be even."

                # token count **for latents only** (match stock mu usage)
                tile_tokens = (tile_lat_h // 2) * (tile_lat_w // 2)
                print(f"tile_tokens: {tile_tokens}")

                # make a fresh scheduler for this tile, with μ(tile)
                tile_sched = SchedulerCls(**self.scheduler.config)
                _ts, _ = retrieve_timesteps(
                    tile_sched, num_inference_steps, device, sigmas=sigmas,
                    mu=calculate_shift(
                        tile_tokens,
                        self.scheduler.config.get("base_image_seq_len", 256),
                        self.scheduler.config.get("max_image_seq_len", 4096),
                        self.scheduler.config.get("base_shift", 0.5),
                        self.scheduler.config.get("max_shift", 1.15),
                    ),
                )
                tile_sched.set_begin_index(0)

                tile_schedulers.append(tile_sched)
                tile_timesteps.append(_ts)
                tile_infos.append((r0, r1, c0, c1, r0o, r1o, c0o, c1o))

        # fp32 fusion accumulators
        accum_dtype = torch.float32
        value = torch.zeros((B, C, H, W), device=latents.device, dtype=accum_dtype)
        count = torch.zeros((B, C, H, W), device=latents.device, dtype=accum_dtype)

        # ---------------------------
        # 7) Denoising loop
        # ---------------------------
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, _ in enumerate(timesteps):  # index only; each tile uses its own t
                if self.interrupt:
                    continue

                # current packed x_t -> unpack for slicing
                lat_unpk = self._unpack_latents(latents, height, width, self.vae_scale_factor)

                value.zero_()
                count.zero_()

                if shuffle_tiles:
                    import random
                    order = list(range(len(tiles)))
                    random.shuffle(order)
                else:
                    order = range(len(tiles))

                for idx in order:
                    py0, py1, px0, px1 = tiles[idx]
                    r0, r1, c0, c1, r0o, r1o, c0o, c1o = tile_infos[idx]

                    # present overlaps
                    top_ov    = r0 - r0o
                    bottom_ov = r1o - r1
                    left_ov   = c0 - c0o
                    right_ov  = c1o - c1

                    # IDs patch bounds
                    py0o, py1o = r0o // 2, r1o // 2
                    if circular_padding:
                        px0o, px1o = (c0o // 2), (c1o // 2)
                    else:
                        px0o, px1o = max(px0 - ov // 2, 0), min(px1 + ov // 2, Wp)

                    # crop latent pixels at x_t
                    if circular_padding:
                        lat_tile_unpk = _slice_wrap_width_tensor(lat_unpk, r0o, r1o, c0o, c1o)
                    else:
                        lat_tile_unpk = lat_unpk[:, :, r0o:r1o, c0o:c1o]

                    tile_lat_h, tile_lat_w = lat_tile_unpk.shape[-2:]
                    tile_pix_h = tile_lat_h * self.vae_scale_factor
                    tile_pix_w = tile_lat_w * self.vae_scale_factor

                    # pack -> tokens
                    lat_tile_pk = self._pack_latents(
                        lat_tile_unpk, B, self.transformer.config.in_channels // 4, tile_lat_h, tile_lat_w
                    )
                    tile_patch_h = tile_lat_h // 2
                    tile_patch_w = tile_lat_w // 2
                    expected_tokens = tile_patch_h * tile_patch_w

                    # slice IDs (global coords)
                    if circular_padding:
                        patch_rows = full_latent_ids[py0o:py1o, :, :]
                        tile_latent_ids = _slice_wrap_width_patches(patch_rows, px0 - ov // 2, px1 + ov // 2).reshape(-1, 3)
                    else:
                        tile_latent_ids = full_latent_ids[py0o:py1o, px0o:px1o].reshape(-1, 3)
                    assert tile_latent_ids.shape[0] == expected_tokens

                    # optional img tile
                    if img_unpk0 is not None:
                        if circular_padding:
                            img_tile_unpk = _slice_wrap_width_tensor(img_unpk0, r0o, r1o, c0o, c1o)
                        else:
                            img_tile_unpk = img_unpk0[:, :, r0o:r1o, c0o:c1o]
                        img_tile_pk = self._pack_latents(
                            img_tile_unpk, B, self.transformer.config.in_channels // 4, tile_lat_h, tile_lat_w
                        )
                        assert img_tile_pk.shape[1] == expected_tokens

                        if circular_padding:
                            patch_rows_img = full_image_ids[py0o:py1o, :, :]
                            tile_image_ids = _slice_wrap_width_patches(patch_rows_img, px0 - ov // 2, px1 + ov // 2).reshape(-1, 3)
                        else:
                            tile_image_ids = full_image_ids[py0o:py1o, px0o:px1o].reshape(-1, 3)

                        latent_model_input = torch.cat([lat_tile_pk, img_tile_pk], dim=1)
                        tile_ids = torch.cat([tile_latent_ids, tile_image_ids], dim=0)
                    else:
                        latent_model_input = lat_tile_pk
                        tile_ids = tile_latent_ids

                    # t for THIS tile/step (μ depends on tile size)
                    t_tile = tile_timesteps[idx][i].expand(latent_model_input.shape[0]).to(latent_model_input.dtype)

                    # IP adapter embeds
                    if image_embeds is not None:
                        self._joint_attention_kwargs["ip_adapter_image_embeds"] = image_embeds

                    pos_noise_pred = self.transformer(
                        hidden_states=latent_model_input,
                        timestep=t_tile / 1000,
                        guidance=guidance,
                        pooled_projections=pooled_prompt_embeds,
                        encoder_hidden_states=prompt_embeds,
                        txt_ids=text_ids,
                        img_ids=tile_ids,
                        joint_attention_kwargs=self.joint_attention_kwargs,
                        return_dict=False,
                    )[0]
                    pos_noise_pred = pos_noise_pred[:, : lat_tile_pk.size(1)]

                    if do_true_cfg:
                        if negative_image_embeds is not None:
                            self._joint_attention_kwargs["ip_adapter_image_embeds"] = negative_image_embeds
                        neg_noise_pred = self.transformer(
                            hidden_states=latent_model_input,
                            timestep=t_tile / 1000,
                            guidance=guidance,
                            pooled_projections=negative_pooled_prompt_embeds,
                            encoder_hidden_states=negative_prompt_embeds,
                            txt_ids=negative_text_ids,
                            img_ids=tile_ids,
                            joint_attention_kwargs=self.joint_attention_kwargs,
                            return_dict=False,
                        )[0]
                        neg_noise_pred = neg_noise_pred[:, : lat_tile_pk.size(1)]
                        noise_pred = neg_noise_pred + true_cfg_scale * (pos_noise_pred - neg_noise_pred)
                        if guidance_rescale > 0.0:
                            noise_pred = _rescale_noise_cfg(noise_pred, pos_noise_pred, guidance_rescale)
                        if image_embeds is not None:
                            self._joint_attention_kwargs["ip_adapter_image_embeds"] = image_embeds
                    else:
                        noise_pred = pos_noise_pred

                    # step using THIS tile's scheduler
                    step_kwargs = {}
                    if s_churn != 0.0: step_kwargs["s_churn"] = s_churn
                    if s_noise != 1.0: step_kwargs["s_noise"] = s_noise
                    if generator is not None: step_kwargs["generator"] = generator

                    prev_lat_tile_pk = tile_schedulers[idx].step(
                        noise_pred, t_tile, lat_tile_pk, return_dict=False, **step_kwargs
                    )[0]

                    # unpack to latent pixels (with the same H/W mapping)
                    prev_lat_tile_unpk = self._unpack_latents(prev_lat_tile_pk, tile_pix_h, tile_pix_w, self.vae_scale_factor)

                    # weights (fp32)
                    wy = _tile_weights_1d(r1o - r0o, top_ov, bottom_ov, device=prev_lat_tile_unpk.device, dtype=accum_dtype)
                    wx = _tile_weights_1d(c1o - c0o, left_ov, right_ov, device=prev_lat_tile_unpk.device, dtype=accum_dtype)
                    w2d = (wy.view(1, 1, -1, 1) * wx.view(1, 1, 1, -1)).clamp_min(1e-6)

                    tile32 = prev_lat_tile_unpk.to(accum_dtype)
                    if circular_padding:
                        _add_with_wrap(value, tile32 * w2d, r0o, r1o, c0o, c1o)
                        _add_with_wrap(count, w2d.expand_as(tile32), r0o, r1o, c0o, c1o)
                    else:
                        value[:, :, r0o:r1o, c0o:c1o] += tile32 * w2d
                        count[:, :, r0o:r1o, c0o:c1o] += w2d

                # fuse and repack
                lat_unpk_next = (value / count.clamp_min(1e-6)).to(lat_unpk0.dtype)
                latents = self._pack_latents(lat_unpk_next, B, self.transformer.config.in_channels // 4, H, W)

                if callback_on_step_end is not None:
                    callback_kwargs = {k: locals()[k] for k in callback_on_step_end_tensor_inputs}
                    callback_outputs = callback_on_step_end(self, i, timesteps[i], callback_kwargs)
                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)

                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    progress_bar.update()
                if XLA_AVAILABLE:
                    xm.mark_step()

        self._current_timestep = None

        # ---------- decode ----------
        if output_type == "latent":
            image = latents
        else:
            latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
            latents = (latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
            image = self.vae.decode(latents, return_dict=False)[0]
            image = self.image_processor.postprocess(image, output_type=output_type)

        self.maybe_free_model_hooks()

        if not return_dict:
            return (image,)

        return FluxPipelineOutput(images=image)

