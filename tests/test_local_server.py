import base64
import io

import pytest
from PIL import Image

from paintress.providers import local_server as ls_mod
from paintress.providers.local_server import LocalServerProvider
from paintress.types import ImageSpec


def _png_b64():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (50, 100, 150)).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.fixture(autouse=True)
def _operator_checkpoint(monkeypatch):
    """Transport tests call generate() without a catalog model, which needs
    an operator checkpoint (there is no built-in default). Profile tests
    delete it to exercise the model's own files."""
    monkeypatch.setenv("CLAIR_OBSCUR_MODEL", "generic.safetensors")


@pytest.mark.asyncio
async def test_a1111_post_returns_bytes(monkeypatch):
    monkeypatch.setenv("CLAIR_OBSCUR_BACKEND", "a1111")
    monkeypatch.setenv("CLAIR_OBSCUR_PORT", "7860")

    class _Resp:
        status_code = 200
        def json(self): return {"images": [_png_b64()], "info": "{\"seed\": 99}"}
        def raise_for_status(self): pass

    class _Client:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, url, **kw):
            assert "/sdapi/v1/txt2img" in url
            return _Resp()

    monkeypatch.setattr("paintress.providers.local_server.httpx.AsyncClient", _Client)

    prov = LocalServerProvider()
    data, meta = await prov.generate(
        ImageSpec(prompt="a cat", out_dir="/tmp", seed=99, width=512, height=512),
        base_url="http://127.0.0.1:7860",
    )
    assert data.startswith(b"\x89PNG")
    assert meta["seed_used"] == 99


@pytest.mark.asyncio
async def test_a1111_accepts_data_uri_prefix(monkeypatch):
    """A1111 response with data:image/...;base64, prefix must decode correctly."""
    monkeypatch.setenv("CLAIR_OBSCUR_BACKEND", "a1111")
    raw_b64 = _png_b64()
    data_uri = f"data:image/png;base64,{raw_b64}"

    class _Resp:
        status_code = 200
        def json(self): return {"images": [data_uri], "info": "{}"}
        def raise_for_status(self): pass

    class _Client:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, url, **kw): return _Resp()

    monkeypatch.setattr("paintress.providers.local_server.httpx.AsyncClient", _Client)
    data, _ = await LocalServerProvider().generate(
        ImageSpec(prompt="x", out_dir="/tmp", seed=1, width=32, height=32),
        base_url="http://127.0.0.1:7860",
    )
    assert data.startswith(b"\x89PNG")


@pytest.mark.asyncio
async def test_comfyui_prompt_then_history_poll(monkeypatch):
    monkeypatch.setenv("CLAIR_OBSCUR_BACKEND", "comfyui")
    monkeypatch.setenv("CLAIR_OBSCUR_PORT", "8188")

    state = {"posted": False, "history_calls": 0, "viewed": False}

    class _PromptResp:
        status_code = 200
        def json(self): return {"prompt_id": "abc-123"}
        def raise_for_status(self): pass
    class _HistEmpty:
        status_code = 200
        def json(self): return {}
        def raise_for_status(self): pass
    class _HistDone:
        status_code = 200
        def json(self):
            return {"abc-123": {"outputs": {"9": {"images": [{
                "filename": "out.png", "subfolder": "", "type": "output",
            }]}}}}
        def raise_for_status(self): pass

    _VIEW_BODY = b"\x89PNG\r\n\x1a\nFAKE"

    class _ViewResp:
        status_code = 200
        def raise_for_status(self): pass
        async def aiter_bytes(self, chunk_size=None):
            yield _VIEW_BODY

    class _ViewCtx:
        async def __aenter__(self):
            state["viewed"] = True
            return _ViewResp()
        async def __aexit__(self, *a): return False

    class _Client:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, url, **kw):
            state["posted"] = True
            return _PromptResp()
        async def get(self, url, **kw):
            if "/history/" in url:
                state["history_calls"] += 1
                return _HistEmpty() if state["history_calls"] < 2 else _HistDone()
            raise AssertionError(url)
        def stream(self, method, url, **kw):
            if "/view" in url:
                return _ViewCtx()
            raise AssertionError(url)

    monkeypatch.setattr("paintress.providers.local_server.httpx.AsyncClient", _Client)
    monkeypatch.setattr(ls_mod, "_PROMPT_POLL_INTERVAL", 0.01)

    data, meta = await LocalServerProvider().generate(
        ImageSpec(prompt="a dog", out_dir="/tmp", seed=7, width=512, height=512),
        base_url="http://127.0.0.1:8188",
    )
    assert state["posted"] and state["viewed"]
    assert data.startswith(b"\x89PNG")
    assert meta["seed_used"] == 7


@pytest.mark.asyncio
async def test_comfyui_view_raises_when_response_exceeds_cap(monkeypatch):
    """ComfyUI /view stream that exceeds _MAX_BYTES → RuntimeError('response_too_large')."""
    monkeypatch.setenv("CLAIR_OBSCUR_BACKEND", "comfyui")
    monkeypatch.setattr(ls_mod, "_MAX_BYTES", 10)
    monkeypatch.setattr(ls_mod, "_PROMPT_POLL_INTERVAL", 0.01)

    class _PromptResp:
        status_code = 200
        def json(self): return {"prompt_id": "cap-test"}
        def raise_for_status(self): pass

    class _HistDone:
        status_code = 200
        def json(self):
            return {"cap-test": {"outputs": {"9": {"images": [{
                "filename": "big.png", "subfolder": "", "type": "output",
            }]}}}}
        def raise_for_status(self): pass

    class _BigViewResp:
        status_code = 200
        def raise_for_status(self): pass
        async def aiter_bytes(self, chunk_size=None):
            yield b"X" * 20  # 20 > 10

    class _BigViewCtx:
        async def __aenter__(self): return _BigViewResp()
        async def __aexit__(self, *a): return False

    class _Client:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, url, **kw): return _PromptResp()
        async def get(self, url, **kw): return _HistDone()
        def stream(self, method, url, **kw): return _BigViewCtx()

    monkeypatch.setattr("paintress.providers.local_server.httpx.AsyncClient", _Client)
    with pytest.raises(RuntimeError, match="response_too_large"):
        await LocalServerProvider().generate(
            ImageSpec(prompt="x", out_dir="/tmp", seed=1),
            base_url="http://127.0.0.1:8188",
        )


def test_available_reflects_exe_present(monkeypatch, tmp_path):
    monkeypatch.setenv("CLAIR_OBSCUR_EXE", str(tmp_path / "no_such_exe"))
    assert LocalServerProvider().available() is False
    exe = tmp_path / "exe"; exe.write_text("x")
    monkeypatch.setenv("CLAIR_OBSCUR_EXE", str(exe))
    assert LocalServerProvider().available() is True


def _capturing_comfy_client(state):
    """Fake httpx.AsyncClient for the ComfyUI path that records the posted
    workflow and completes on the first /history poll."""
    class _Resp:
        status_code = 200
        def __init__(self, body): self._body = body
        def json(self): return self._body
        def raise_for_status(self): pass

    class _ViewResp:
        status_code = 200
        def raise_for_status(self): pass
        async def aiter_bytes(self, chunk_size=None):
            yield base64.b64decode(_png_b64())

    class _ViewCtx:
        async def __aenter__(self): return _ViewResp()
        async def __aexit__(self, *a): return False

    class _Client:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, url, json=None, **kw):
            state["workflow"] = json["prompt"]
            return _Resp({"prompt_id": "p1"})
        async def get(self, url, **kw):
            return _Resp({"p1": {"outputs": {"9": {"images": [{
                "filename": "a.png", "subfolder": "", "type": "output"}]}}}})
        def stream(self, method, url, **kw): return _ViewCtx()

    return _Client


@pytest.mark.asyncio
async def test_comfyui_unset_seed_is_randomized_and_reported(monkeypatch):
    """seed=None must not pin every image to seed 0 (identical output for the
    same prompt); the seed actually used is reported back, like Pollinations."""
    monkeypatch.setenv("CLAIR_OBSCUR_BACKEND", "comfyui")
    used = []
    for _ in range(4):
        state = {}
        monkeypatch.setattr("paintress.providers.local_server.httpx.AsyncClient",
                            _capturing_comfy_client(state))
        _, meta = await LocalServerProvider().generate(
            ImageSpec(prompt="x", out_dir="."), base_url="http://127.0.0.1:8188")
        posted_seed = state["workflow"]["3"]["inputs"]["seed"]
        assert meta["seed_used"] == posted_seed
        used.append(posted_seed)
    assert 0 not in used
    assert len(set(used)) > 1


@pytest.mark.asyncio
async def test_comfyui_explicit_seed_is_honoured(monkeypatch):
    monkeypatch.setenv("CLAIR_OBSCUR_BACKEND", "comfyui")
    state = {}
    monkeypatch.setattr("paintress.providers.local_server.httpx.AsyncClient",
                        _capturing_comfy_client(state))
    _, meta = await LocalServerProvider().generate(
        ImageSpec(prompt="x", out_dir=".", seed=42), base_url="http://127.0.0.1:8188")
    assert state["workflow"]["3"]["inputs"]["seed"] == 42
    assert meta["seed_used"] == 42


@pytest.mark.asyncio
async def test_comfyui_without_any_model_fails_before_posting(monkeypatch):
    """ComfyUI rejects any ckpt_name that is not a file in models/checkpoints,
    so a built-in default name only fails later, on the server. No catalog
    model and no operator checkpoint → clear error, nothing posted."""
    monkeypatch.setenv("CLAIR_OBSCUR_BACKEND", "comfyui")
    monkeypatch.delenv("CLAIR_OBSCUR_MODEL", raising=False)
    state = {}
    monkeypatch.setattr("paintress.providers.local_server.httpx.AsyncClient",
                        _capturing_comfy_client(state))
    with pytest.raises(RuntimeError, match="comfyui_no_model"):
        await LocalServerProvider().generate(
            ImageSpec(prompt="x", out_dir="."), base_url="http://127.0.0.1:8188")
    assert "workflow" not in state


def _turbo_model():
    from types import SimpleNamespace
    return SimpleNamespace(
        name="clair_obscur/sdxl-turbo", provider="clair_obscur",
        checkpoint="turbo.safetensors", native_px=512, steps=4, cfg=1.0,
        sampler="euler_ancestral", scheduler="sgm_uniform",
    )


def _flux3_model():
    from types import SimpleNamespace
    return SimpleNamespace(
        name="clair_obscur/flux3-klein", provider="clair_obscur",
        unet="klein.safetensors", text_encoder="qwen3vl.safetensors",
        text_encoder_type="flux3", vae="flux2-vae.safetensors",
        latent="EmptyFlux2LatentImage", native_px=1024,
        steps=16, cfg=1.0, sampler="euler", scheduler="simple",
    )


@pytest.mark.asyncio
async def test_comfyui_split_file_model_uses_its_own_loaders(monkeypatch):
    """FLUX.2/3-class models ship diffusion weights, text encoder and VAE as
    separate files: UNETLoader + CLIPLoader(type) + VAELoader feed the
    sampler, encoders and decoder; no CheckpointLoaderSimple. Graph verified
    against a real ComfyUI 0.48 (2026-12-15)."""
    wf = await _post_workflow(
        monkeypatch, ImageSpec(prompt="a fox", out_dir=".", width=1024,
                               height=1024, negative_prompt="blur"),
        _flux3_model())
    by_type = {n["class_type"]: (nid, n) for nid, n in wf.items()}
    assert "CheckpointLoaderSimple" not in by_type
    unet_id, unet = by_type["UNETLoader"]
    clip_id, clip = by_type["CLIPLoader"]
    vae_id, vae = by_type["VAELoader"]
    assert unet["inputs"] == {"unet_name": "klein.safetensors",
                              "weight_dtype": "default"}
    assert clip["inputs"] == {"clip_name": "qwen3vl.safetensors",
                              "type": "flux3", "device": "default"}
    assert vae["inputs"] == {"vae_name": "flux2-vae.safetensors"}
    k = wf["3"]["inputs"]
    assert k["model"] == [unet_id, 0]
    assert (k["steps"], k["cfg"], k["sampler_name"], k["scheduler"]) == \
        (16, 1.0, "euler", "simple")
    assert wf["6"]["inputs"] == {"text": "a fox", "clip": [clip_id, 0]}
    assert wf["7"]["inputs"] == {"text": "blur", "clip": [clip_id, 0]}
    assert wf["8"]["inputs"]["vae"] == [vae_id, 0]
    assert wf["5"]["class_type"] == "EmptyFlux2LatentImage"
    assert (wf["5"]["inputs"]["width"], wf["5"]["inputs"]["height"]) == \
        (1024, 1024)


@pytest.mark.asyncio
async def test_comfyui_operator_checkpoint_does_not_touch_split_models(monkeypatch):
    """CLAIR_OBSCUR_MODEL overrides an all-in-one checkpoint only."""
    wf = await _post_workflow(
        monkeypatch, ImageSpec(prompt="x", out_dir="."), _flux3_model())
    assert all(n["class_type"] != "CheckpointLoaderSimple" for n in wf.values())


async def _post_workflow(monkeypatch, spec, model):
    monkeypatch.setenv("CLAIR_OBSCUR_BACKEND", "comfyui")
    state = {}
    monkeypatch.setattr("paintress.providers.local_server.httpx.AsyncClient",
                        _capturing_comfy_client(state))
    await LocalServerProvider().generate(
        spec, base_url="http://127.0.0.1:8188", model=model)
    return state["workflow"]


def _saved_image_source(wf):
    """Node id feeding SaveImage."""
    save = next(n for n in wf.values() if n["class_type"] == "SaveImage")
    return save["inputs"]["images"][0]


@pytest.mark.asyncio
async def test_comfyui_applies_the_models_sampling_profile(monkeypatch):
    """The checkpoint's sampling regime comes from the pick's model (hoca's
    catalog). SDXL-Turbo under the generic 20-step/cfg-7 regime renders
    burnt, duplicated output (verified on a real ComfyUI 2026-12-11)."""
    monkeypatch.delenv("CLAIR_OBSCUR_MODEL", raising=False)
    wf = await _post_workflow(
        monkeypatch, ImageSpec(prompt="x", out_dir=".", width=512, height=512),
        _turbo_model())
    k = wf["3"]["inputs"]
    assert (k["steps"], k["cfg"], k["sampler_name"], k["scheduler"]) == \
        (4, 1.0, "euler_ancestral", "sgm_uniform")
    assert wf["4"]["inputs"]["ckpt_name"] == "turbo.safetensors"


@pytest.mark.asyncio
async def test_comfyui_renders_at_native_budget_then_resizes_to_exact_size(monkeypatch):
    """350x200 rendered directly is soft and comes back 344x200 (latents are
    /8). Render at the model's native pixel budget in the requested aspect,
    then scale to EXACTLY the requested size."""
    wf = await _post_workflow(
        monkeypatch, ImageSpec(prompt="x", out_dir=".", width=350, height=200),
        _turbo_model())
    lat = wf["5"]["inputs"]
    rw, rh = lat["width"], lat["height"]
    assert rw % 64 == 0 and rh % 64 == 0
    assert 0.75 * 512 * 512 <= rw * rh <= 1.25 * 512 * 512
    assert abs(rw / rh - 350 / 200) < 0.15
    scale = wf[_saved_image_source(wf)]
    assert scale["class_type"] == "ImageScale"
    assert (scale["inputs"]["width"], scale["inputs"]["height"]) == (350, 200)
    assert scale["inputs"]["crop"] == "center"


@pytest.mark.asyncio
async def test_comfyui_square_native_request_needs_no_resize(monkeypatch):
    wf = await _post_workflow(
        monkeypatch, ImageSpec(prompt="x", out_dir=".", width=512, height=512),
        _turbo_model())
    assert (wf["5"]["inputs"]["width"], wf["5"]["inputs"]["height"]) == (512, 512)
    assert wf[_saved_image_source(wf)]["class_type"] == "VAEDecode"


@pytest.mark.asyncio
async def test_comfyui_unprofiled_model_keeps_generic_sd_defaults(monkeypatch):
    """A pick without a profile (standalone use) keeps generic SD sampling and
    renders at the requested size; a non-/8 size is still returned exact."""
    from types import SimpleNamespace
    wf = await _post_workflow(
        monkeypatch, ImageSpec(prompt="x", out_dir=".", width=350, height=200),
        SimpleNamespace(provider="clair_obscur"))
    k = wf["3"]["inputs"]
    assert (k["steps"], k["cfg"], k["sampler_name"], k["scheduler"]) == \
        (20, 7.0, "euler", "normal")
    assert (wf["5"]["inputs"]["width"], wf["5"]["inputs"]["height"]) == (344, 200)
    scale = wf[_saved_image_source(wf)]
    assert (scale["inputs"]["width"], scale["inputs"]["height"]) == (350, 200)


@pytest.mark.asyncio
async def test_comfyui_spec_steps_override_profile(monkeypatch):
    wf = await _post_workflow(
        monkeypatch,
        ImageSpec(prompt="x", out_dir=".", width=512, height=512, steps=2),
        _turbo_model())
    assert wf["3"]["inputs"]["steps"] == 2


@pytest.mark.asyncio
async def test_comfyui_env_checkpoint_overrides_model(monkeypatch):
    monkeypatch.setenv("CLAIR_OBSCUR_MODEL", "operator.safetensors")
    wf = await _post_workflow(
        monkeypatch, ImageSpec(prompt="x", out_dir=".", width=512, height=512),
        _turbo_model())
    assert wf["4"]["inputs"]["ckpt_name"] == "operator.safetensors"


def test_available_ignores_a_stale_clair_obscur_singleton(monkeypatch, tmp_path):
    """clair_obscur's config only ever comes from env, so its cached
    singleton can only be a STALE copy of it. available() must follow the
    current env (same source as hoca's selection gate), not the cache."""
    import clair_obscur
    exe = tmp_path / "exe"; exe.write_text("x")
    monkeypatch.setenv("CLAIR_OBSCUR_EXE", str(exe))
    monkeypatch.setattr(clair_obscur, "_singleton", None)
    assert clair_obscur.available() is True          # singleton caches exe
    monkeypatch.setenv("CLAIR_OBSCUR_EXE", str(tmp_path / "gone"))
    assert LocalServerProvider().available() is False
    monkeypatch.setattr(clair_obscur, "_singleton", None)
