# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Frontend assets, image/video specs, and chat template annotation for Ling-3.3-flash."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from hyperflare_recipes.components.frontend_assets import verified_file_asset
from ignition.declaration import SamplingDefaults
from ignition.preparation.frontend import (
    ImageProcessorSpec,
    VideoInputSpec,
    annotated_template_asset,
    prepare_frontend,
)

from .config import (
    EOS_TOKEN_IDS,
    IMAGE_TOKEN_ID,
    VIDEO_END_TOKEN_ID,
    VIDEO_START_TOKEN_ID,
    VIDEO_TOKEN_ID,
    VISION_CLIP_MEAN,
    VISION_CLIP_STD,
    VISION_MAX_PIXELS,
    VISION_MIN_PIXELS,
)

ASSETS = Path(__file__).with_name("assets")
CHAT_TEMPLATE_PATCH = ASSETS / "chat_template.patch.json"

# Recommended sampling defaults from generation_config.json & model card.
SAMPLING_DEFAULTS = SamplingDefaults(
    temperature=1.0,
    top_p=0.95,
    top_k=20,
)


def _extract_ling33_image(image: dict, model: dict) -> dict:
    return {
        "min_pixels": int(image.get("min_pixels", VISION_MIN_PIXELS)),
        "max_pixels": int(image.get("max_pixels", VISION_MAX_PIXELS)),
        "position_side": 48,
        "image_token_id": int(model.get("image_token_id", IMAGE_TOKEN_ID)),
        "video_token_id": int(model.get("video_token_id", VIDEO_TOKEN_ID)),
        "image_mean": list(image.get("image_mean", VISION_CLIP_MEAN)),
        "image_std": list(image.get("image_std", VISION_CLIP_STD)),
        "centered_mrope": True,
        "image_trailing_newline": True,
        "video_start_token_id": int(model.get("video_start_token_id", VIDEO_START_TOKEN_ID)),
        "video_end_token_id": int(model.get("video_end_token_id", VIDEO_END_TOKEN_ID)),
    }


LING33_IMAGE_SPEC = ImageProcessorSpec(
    profile="qwen",
    label="Ling-3.3",
    image_processor_fields={
        "processor_class": "BailingMM2Processor",
        "image_processor_type": "BailingMM2ImageProcessor",
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "image_mean": list(VISION_CLIP_MEAN),
        "image_std": list(VISION_CLIP_STD),
    },
    model_fields={"model_type": "bailing_moe_v3_vl"},
    vision_fields={
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "in_channels": 3,
        "num_position_embeddings": 2304,
    },
    extract=_extract_ling33_image,
    default_preprocessor="preprocessor_config.json",
)

# BailingMM2 video sampling defaults: 2 fps, 2-frame tubelets, interleaved `<X.X seconds>` timestamps.
LING33_VIDEO_SPEC = VideoInputSpec(
    temporal_patch_size=2,
    chunk_frames=2,
    fps=2.0,
    min_frames=4,
    max_frames=256,
    min_pixels=VISION_MIN_PIXELS,
    max_pixels=786_432,
    framing="timestamped_bracketed",
)


def chat_template_asset(snapshot: str | Path, *, cache_dir=None) -> dict[str, str]:
    """Return the message-boundary-annotated chat template asset for a Ling-3.3-flash snapshot."""
    del cache_dir
    template_path = Path(snapshot) / "chat_template.jinja"
    if not template_path.is_file():
        raise FileNotFoundError(f"Ling-3.3 snapshot is missing chat_template.jinja: {template_path}")
    source = template_path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    patch_meta = json.loads(CHAT_TEMPLATE_PATCH.read_text(encoding="utf-8"))
    if patch_meta.get("source_sha256") != digest:
        raise ValueError(
            f"Ling-3.3 chat_template.jinja sha256 {digest} does not match pinned patch {patch_meta.get('source_sha256')}"
        )
    return annotated_template_asset(source, CHAT_TEMPLATE_PATCH)


def runtime_assets(snapshot: str | Path, *, cache_dir=None) -> dict[str, dict[str, str]]:
    """Return verified tokenizer and annotated chat template descriptors for native core export."""
    root = Path(snapshot)
    return {
        "tokenizer": verified_file_asset(root / "tokenizer.json"),
        "chat_template": chat_template_asset(root, cache_dir=cache_dir),
    }


def prepare(snapshot: str | Path, *, vision: bool = True) -> dict:
    """Build validated Helios FrontendSettings for Ling-3.3-flash."""
    root = Path(snapshot)
    return prepare_frontend(
        root,
        eos_token_ids=list(EOS_TOKEN_IDS),
        image_spec=LING33_IMAGE_SPEC if vision else None,
        video_spec=LING33_VIDEO_SPEC if vision else None,
        preprocessor=root / "preprocessor_config.json",
    )
