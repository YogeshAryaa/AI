"""Small API client for a local ComfyUI server used by the Studio image tool."""
import asyncio
import logging
import secrets

import httpx

from .config import cfg

log = logging.getLogger("rag.comfyui")


def _base() -> str:
    return cfg.comfyui_url.rstrip("/")


async def status() -> dict:
    """Report whether ComfyUI is reachable and which checkpoints it can use."""
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(5, connect=2), follow_redirects=False) as client:
            r = await client.get(f"{_base()}/object_info/CheckpointLoaderSimple")
            r.raise_for_status()
            info = r.json().get("CheckpointLoaderSimple", {})
            choices = (info.get("input", {}).get("required", {}).get("ckpt_name", [[]]) or [[]])[0]
            checkpoints = choices if isinstance(choices, list) else []
        return {"ok": True, "url": _base(), "checkpoints": checkpoints,
                "error": None if checkpoints else "No checkpoint models found in ComfyUI/models/checkpoints."}
    except Exception as exc:
        return {"ok": False, "url": _base(), "checkpoints": [],
                "error": f"Cannot connect to ComfyUI at {_base()}: {exc}"}


def _workflow(prompt: str, negative_prompt: str, width: int, height: int, checkpoint: str) -> dict:
    seed = secrets.randbelow(2**32)
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_prompt, "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {
            "seed": seed, "steps": 20, "cfg": 6.5, "sampler_name": "euler",
            "scheduler": "normal", "denoise": 1, "model": ["1", 0],
            "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0]}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage", "inputs": {"filename_prefix": "AskMyData", "images": ["6", 0]}},
    }


async def generate(prompt: str, negative_prompt: str, width: int, height: int) -> bytes:
    """Submit a standard text-to-image graph and return its first PNG output."""
    connection_timeout = httpx.Timeout(10, connect=3)
    try:
        async with httpx.AsyncClient(timeout=connection_timeout, follow_redirects=False) as client:
            info_res = await client.get(f"{_base()}/object_info/CheckpointLoaderSimple")
            info_res.raise_for_status()
            info = info_res.json().get("CheckpointLoaderSimple", {})
            choices = (info.get("input", {}).get("required", {}).get("ckpt_name", [[]]) or [[]])[0]
            checkpoints = choices if isinstance(choices, list) else []
            if not checkpoints:
                raise RuntimeError("ComfyUI is running, but no checkpoint model is installed. Add a compatible .safetensors model to ComfyUI/models/checkpoints and restart ComfyUI.")
            submit = await client.post(f"{_base()}/prompt", json={
                "prompt": _workflow(prompt, negative_prompt, width, height, checkpoints[0]),
                "client_id": "ask-my-data"})
            submit.raise_for_status()
            prompt_id = submit.json().get("prompt_id")
            if not prompt_id:
                raise RuntimeError("ComfyUI accepted no job: /prompt response did not contain prompt_id")

            deadline = asyncio.get_running_loop().time() + cfg.comfyui_timeout_seconds
            while asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(1)
                history_res = await client.get(f"{_base()}/history/{prompt_id}")
                history_res.raise_for_status()
                job = history_res.json().get(prompt_id, {})
                outputs = job.get("outputs", {})
                images = next((node.get("images", []) for node in outputs.values() if node.get("images")), [])
                if images:
                    image = images[0]
                    image_res = await client.get(f"{_base()}/view", params={
                        "filename": image["filename"], "subfolder": image.get("subfolder", ""),
                        "type": image.get("type", "output")})
                    image_res.raise_for_status()
                    return image_res.content
                status = job.get("status", {})
                if status.get("completed") or status.get("status_str") == "error":
                    messages = status.get("messages", [])
                    detail = str(messages[-1])[:500] if messages else "no image was produced"
                    raise RuntimeError(f"ComfyUI generation failed: {detail}")
            raise RuntimeError(f"ComfyUI job {prompt_id} did not finish within {cfg.comfyui_timeout_seconds} seconds")
    except RuntimeError:
        raise
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text[:500]
        raise RuntimeError(f"ComfyUI HTTP {exc.response.status_code}: {detail}") from exc
    except Exception as exc:
        log.exception("ComfyUI image generation failed")
        raise RuntimeError(f"ComfyUI is unavailable at {_base()}: {exc}") from exc


