"""LocalServerProvider — paintress provider that calls clair_obscur's local
backend (ComfyUI default, A1111 via env). Backend chosen via clair_obscur
config so paintress doesn't duplicate config logic."""
from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import random
from typing import Tuple

import httpx

from ..types import ImageSpec

_PROMPT_POLL_INTERVAL = 1.0
_PROMPT_TIMEOUT = 180.0
_MAX_BYTES = 25 * 1024 * 1024  # 25 MB — cap against runaway provider responses


def _sampling_profile(model) -> dict:
    """The model's weights and sampling regime, read off the picked model
    (hoca's catalog entry carries it). Two layouts: an all-in-one
    ``checkpoint`` (SD/SDXL), or split files — ``unet`` + ``text_encoder``
    (+ its loader ``text_encoder_type``) + ``vae`` (FLUX.2/3 class), which
    also name their empty-``latent`` node. A pick without a profile —
    standalone use — gets generic Stable Diffusion sampling at the
    requested size (native_px 0)."""
    def _get(attr, default):
        return getattr(model, attr, None) or default
    return {
        "checkpoint": _get("checkpoint", ""),
        "unet": _get("unet", ""),
        "text_encoder": _get("text_encoder", ""),
        "text_encoder_type": _get("text_encoder_type", ""),
        "vae": _get("vae", ""),
        "latent": _get("latent", "EmptyLatentImage"),
        "native_px": int(_get("native_px", 0)),
        "steps": int(_get("steps", 20)),
        "cfg": float(_get("cfg", 7.0)),
        "sampler": str(_get("sampler", "euler")),
        "scheduler": str(_get("scheduler", "normal")),
    }


def _render_size(width: int, height: int, native_px: int) -> tuple[int, int]:
    """Latent size to render at. With a native resolution, keep the model's
    trained pixel budget (native_px²) in the requested aspect ratio, on the
    64-px grid SDXL is trained on — rendering far off-budget duplicates
    subjects (too big) or goes soft (too small). Without one, the requested
    size floored to the /8 latent grid."""
    if native_px <= 0:
        return max(8, width // 8 * 8), max(8, height // 8 * 8)
    area = native_px * native_px
    aspect = width / height
    rw = max(64, round(math.sqrt(area * aspect) / 64) * 64)
    rh = max(64, round(math.sqrt(area / aspect) / 64) * 64)
    return rw, rh


class LocalServerProvider:
    name = "clair_obscur"

    def available(self) -> bool:
        """True when CLAIR_OBSCUR_EXE names an existing file — the same check
        hoca's selection gate makes. Re-read from env on every call: the
        clair_obscur singleton's config is only ever loaded from env, so it
        can only be a stale copy of it, never a second source."""
        exe = os.getenv("CLAIR_OBSCUR_EXE", "")
        return bool(exe) and os.path.exists(exe)

    async def generate(
        self, spec: ImageSpec, *, base_url: str | None = None, model=None
    ) -> Tuple[bytes, dict]:
        backend = (os.getenv("CLAIR_OBSCUR_BACKEND", "comfyui") or "comfyui").lower()
        if not base_url:
            try:
                from clair_obscur import base_url as _co_base_url
                base_url = _co_base_url()
            except Exception:
                base_url = "http://127.0.0.1:8188"
        if backend == "a1111":
            # A1111 serves whatever checkpoint is selected in its own UI, so
            # the catalog profile is not applied there.
            return await self._a1111(spec, base_url)
        return await self._comfyui(spec, base_url, model)

    async def _a1111(self, spec: ImageSpec, base_url: str) -> Tuple[bytes, dict]:
        url = f"{base_url.rstrip('/')}/sdapi/v1/txt2img"
        payload = {
            "prompt": spec.prompt or "",
            "negative_prompt": spec.negative_prompt or "",
            "width": int(spec.width), "height": int(spec.height),
            "steps": int(spec.steps) if spec.steps else 20,
            "seed": -1 if spec.seed is None else int(spec.seed),
        }
        async with httpx.AsyncClient(timeout=_PROMPT_TIMEOUT) as c:
            resp = await c.post(url, json=payload)
            resp.raise_for_status()
            body = resp.json()
        images = body.get("images") or []
        if not images:
            raise RuntimeError("a1111_no_image")
        data = base64.b64decode(images[0].split(",", 1)[-1])
        info = body.get("info") or "{}"
        try:
            info_d = json.loads(info)
            seed_used = info_d.get("seed", spec.seed)
        except Exception:
            seed_used = spec.seed
        return data, {"seed_used": seed_used}

    async def _comfyui(self, spec: ImageSpec, base_url: str, model=None) -> Tuple[bytes, dict]:
        base = base_url.rstrip("/")
        # Unset seed → random (mirrors PollinationsProvider); a fixed 0 would
        # render the same image for the same prompt every time.
        seed = int(spec.seed) if spec.seed is not None else random.randint(1, 2_000_000_000)
        workflow = self._build_comfyui_workflow(spec, seed, _sampling_profile(model))
        async with httpx.AsyncClient(timeout=_PROMPT_TIMEOUT) as c:
            resp = await c.post(f"{base}/prompt", json={"prompt": workflow})
            resp.raise_for_status()
            prompt_id = (resp.json() or {}).get("prompt_id")
            if not prompt_id:
                raise RuntimeError("comfyui_no_prompt_id")
            deadline = asyncio.get_running_loop().time() + _PROMPT_TIMEOUT
            image_meta = None
            while asyncio.get_running_loop().time() < deadline:
                h = await c.get(f"{base}/history/{prompt_id}")
                h.raise_for_status()
                hist = h.json() or {}
                entry = hist.get(prompt_id)
                if entry and entry.get("outputs"):
                    for _id, out in entry["outputs"].items():
                        imgs = out.get("images") or []
                        if imgs:
                            image_meta = imgs[0]
                            break
                if image_meta is not None:
                    break
                await asyncio.sleep(_PROMPT_POLL_INTERVAL)
            if image_meta is None:
                raise RuntimeError("comfyui_timeout")
            params = {
                "filename": image_meta["filename"],
                "subfolder": image_meta.get("subfolder", ""),
                "type": image_meta.get("type", "output"),
            }
            async with c.stream("GET", f"{base}/view", params=params) as v:
                v.raise_for_status()
                buf = bytearray()
                async for chunk in v.aiter_bytes():
                    buf += chunk
                    if len(buf) > _MAX_BYTES:
                        raise RuntimeError("response_too_large")
            return bytes(buf), {"seed_used": seed}

    def _build_comfyui_workflow(self, spec: ImageSpec, seed: int,
                                profile: dict) -> dict:
        steps = int(spec.steps) if spec.steps else profile["steps"]
        width, height = int(spec.width), int(spec.height)
        render_w, render_h = _render_size(width, height, profile["native_px"])
        if profile["unet"]:
            # Split files: each part has its own loader. ComfyUI validates
            # every filename against its models/<kind> folder.
            loaders = {
                "4": {"class_type": "UNETLoader", "inputs": {
                    "unet_name": profile["unet"], "weight_dtype": "default"}},
                "11": {"class_type": "CLIPLoader", "inputs": {
                    "clip_name": profile["text_encoder"],
                    "type": profile["text_encoder_type"], "device": "default"}},
                "12": {"class_type": "VAELoader",
                       "inputs": {"vae_name": profile["vae"]}},
            }
            model, clip, vae = ["4", 0], ["11", 0], ["12", 0]
        else:
            # Explicit operator override first, then the catalog's
            # checkpoint. There is no built-in fallback: ComfyUI rejects any
            # name that is not a file in models/checkpoints.
            ckpt = os.getenv("CLAIR_OBSCUR_MODEL") or profile["checkpoint"]
            if not ckpt:
                raise RuntimeError(
                    "comfyui_no_model: the pick carries no checkpoint/unet "
                    "and CLAIR_OBSCUR_MODEL is unset")
            loaders = {"4": {"class_type": "CheckpointLoaderSimple",
                             "inputs": {"ckpt_name": ckpt}}}
            model, clip, vae = ["4", 0], ["4", 1], ["4", 2]
        workflow = {
            "3": {"class_type": "KSampler", "inputs": {
                "seed": seed, "steps": steps, "cfg": profile["cfg"],
                "sampler_name": profile["sampler"],
                "scheduler": profile["scheduler"], "denoise": 1.0,
                "model": model, "positive": ["6", 0],
                "negative": ["7", 0], "latent_image": ["5", 0],
            }},
            **loaders,
            "5": {"class_type": profile["latent"], "inputs": {
                "width": render_w, "height": render_h,
                "batch_size": 1,
            }},
            "6": {"class_type": "CLIPTextEncode",
                  "inputs": {"text": spec.prompt or "", "clip": clip}},
            "7": {"class_type": "CLIPTextEncode",
                  "inputs": {"text": spec.negative_prompt or "", "clip": clip}},
            "8": {"class_type": "VAEDecode",
                  "inputs": {"samples": ["3", 0], "vae": vae}},
            "9": {"class_type": "SaveImage",
                  "inputs": {"filename_prefix": "kutai", "images": ["8", 0]}},
        }
        if (render_w, render_h) != (width, height):
            # Callers (e.g. the i2p placeholder swap) need EXACTLY the size
            # they asked for; center-crop absorbs the 64-px grid's aspect drift.
            workflow["10"] = {"class_type": "ImageScale", "inputs": {
                "image": ["8", 0], "upscale_method": "lanczos",
                "width": width, "height": height, "crop": "center",
            }}
            workflow["9"]["inputs"]["images"] = ["10", 0]
        return workflow
