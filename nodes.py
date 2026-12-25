"""Official SFXMint custom nodes for ComfyUI.

Provides keyless search across 12,400+ CC0 1.0 sound effects and 532 seamless looping BGM tracks,
direct WAV download into standard ComfyUI AUDIO tensors (using a free-to-start SFXMint API key),
and optional AI generation for custom SFX, looping ambience, 48 kHz seamless BGM, and locked
character voiceover.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from typing import Any, Dict, List, Optional, Tuple

ORIGIN = "https://sfxmint.com"
USER_AGENT = "sfxmint-comfyui/0.1.0"
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,119}$")
ORDER_ID_RE = re.compile(r"^ord_[a-f0-9]{24}$")

SFX_CATEGORIES = [
    "all",
    "retro-game",
    "ui",
    "impact",
    "weapon",
    "magic",
    "scifi",
    "footsteps",
    "door",
    "nature",
    "water",
    "animal",
    "mechanical",
    "vehicle",
    "glass",
    "paper-fabric",
    "household",
    "office",
    "ambience",
    "voice",
]

MUSIC_COLLECTIONS = [
    "all",
    "8-bit-chiptune",
    "boss-battle",
    "horror-dark",
    "game-menu-lobby",
    "fantasy-rpg",
    "sci-fi-cyberpunk",
    "casual-puzzle",
    "lofi-chill",
    "cinematic-epic",
    "action-arcade",
    "ambient-exploration",
    "vlog-youtube",
]

VOICE_PRESETS = [
    "narrator",
    "companion",
    "announcer",
    "hero",
    "heroine",
    "villain",
    "commander",
    "elder",
    "whisper",
    "youth",
]

VOICE_EMOTIONS = [
    "neutral",
    "calm",
    "excited",
    "urgent",
    "whisper",
    "angry",
    "sad",
    "laugh",
    "shout",
]


def _resolve_key(api_key: str) -> str:
    key = (api_key or "").strip()
    if key:
        return key
    return os.environ.get("SFXMINT_API_KEY", "").strip()


def _format_api_error(status: int, raw: bytes, needs_auth: bool = False) -> str:
    body: Dict[str, Any] = {}
    try:
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
        if isinstance(parsed, dict):
            body = parsed
    except Exception:
        pass

    message = str(body.get("message") or body.get("detail") or body.get("error") or "").strip()
    links = []
    for field in ("pay_url", "buy_url", "connect_url", "website_url"):
        val = body.get(field)
        if isinstance(val, str) and val.startswith("https://"):
            links.append(val)
    tail = f" ({' | '.join(links)})" if links else ""

    if status == 401 or (needs_auth and status == 403):
        if message and links:
            return f"{message}{tail}"
        return (
            message
            or "SFXMint API key is missing or invalid. Create a free key at https://sfxmint.com/dashboard/keys and set api_key or SFXMINT_API_KEY."
        )
    if status in (402, 429):
        if message:
            return f"{message}{tail}"
        return f"SFXMint allowance or credits required (HTTP {status}). Visit https://sfxmint.com/pricing{tail}"
    return f"SFXMint returned HTTP {status}{f': {message}' if message else ''}{tail}"


def _http_request(
    url: str,
    *,
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
    api_key: str = "",
    timeout: float = 45.0,
) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        headers["Accept"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    else:
        headers["Accept"] = "application/json, audio/wav, */*"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as err:
        raw = err.read() if err.fp else b""
        raise RuntimeError(_format_api_error(err.code, raw, needs_auth=bool(api_key))) from err
    except urllib.error.URLError as err:
        raise RuntimeError(f"Could not reach SFXMint ({err.reason})") from err


def _http_json(
    path_or_url: str,
    *,
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
    api_key: str = "",
) -> Any:
    url = path_or_url if path_or_url.startswith("https://") else f"{ORIGIN}{path_or_url}"
    raw = _http_request(url, method=method, payload=payload, api_key=api_key)
    return json.loads(raw.decode("utf-8"))


def decode_wav_to_audio(wav_bytes: bytes) -> Dict[str, Any]:
    """Decode PCM WAV bytes into ComfyUI's standard AUDIO dict: {'waveform': [1, C, N], 'sample_rate': sr}."""
    if len(wav_bytes) < 12 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        raise RuntimeError("SFXMint did not return a valid WAV file.")

    import numpy as np  # ComfyUI ships numpy + torch

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw_frames = wf.readframes(n_frames)

    if sample_width == 2:
        pcm = np.frombuffer(raw_frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 1:
        pcm = (np.frombuffer(raw_frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 3:
        raw_u8 = np.frombuffer(raw_frames, dtype=np.uint8).reshape(-1, 3)
        signed = (
            raw_u8[:, 0].astype(np.int32)
            | (raw_u8[:, 1].astype(np.int32) << 8)
            | (raw_u8[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        pcm = signed.astype(np.float32) / 8388608.0
    elif sample_width == 4:
        pcm = np.frombuffer(raw_frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise RuntimeError(f"Unsupported WAV sample width: {sample_width} bytes")

    if channels > 1:
        pcm = pcm.reshape(-1, channels).T  # [C, N]
    else:
        pcm = pcm.reshape(1, -1)

    pcm = np.ascontiguousarray(pcm, dtype=np.float32)
    try:
        import torch

        waveform = torch.from_numpy(pcm).unsqueeze(0)  # [1, C, N]
    except ImportError:
        waveform = pcm[None, :, :]

    return {"waveform": waveform, "sample_rate": int(sample_rate)}


def _silent_audio(sample_rate: int = 44100) -> Dict[str, Any]:
    import numpy as np

    zeros = np.zeros((1, 2, int(sample_rate * 0.1)), dtype=np.float32)
    try:
        import torch

        waveform = torch.from_numpy(zeros)
    except ImportError:
        waveform = zeros
    return {"waveform": waveform, "sample_rate": sample_rate}


def _poll_order(order_id: str, api_key: str, timeout_s: float = 120.0) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        detail = _http_json(f"/api/v1/orders/{urllib.parse.quote(order_id)}", api_key=api_key)
        status = detail.get("order", {}).get("status")
        files = detail.get("files") or []
        ready = [f for f in files if f.get("status") == "ready" and f.get("url")]
        if status in ("done", "partial") or (ready and status != "generating"):
            if not ready:
                hint = detail.get("failure_hint") or (files[0].get("failure_hint") if files else "")
                raise RuntimeError(f"SFXMint generation produced no ready takes. {hint}".strip())
            return ready[0]
        if status == "failed":
            hint = detail.get("failure_hint") or (files[0].get("failure_hint") if files else "")
            raise RuntimeError(f"SFXMint generation failed (credits refunded). {hint}".strip())
        time.sleep(1.8)
    raise RuntimeError(f"Timed out waiting for SFXMint order {order_id}.")


class SFXMintSearchSFX:
    """Search 12,400+ CC0 1.0 sound effects on SFXMint (keyless search; optional key to download AUDIO tensor)."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "query": ("STRING", {"default": "coin pickup", "multiline": False}),
                "category": (SFX_CATEGORIES, {"default": "all"}),
                "result_index": ("INT", {"default": 0, "min": 0, "max": 29}),
                "max_duration_ms": ("INT", {"default": 0, "min": 0, "max": 60000}),
                "loop_only": ("BOOLEAN", {"default": False}),
                "trimmed": ("BOOLEAN", {"default": True}),
                "download_audio": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "api_key": ("STRING", {"default": "", "multiline": False}),
            },
        }

    RETURN_TYPES = ("AUDIO", "STRING", "STRING", "INT", "FLOAT", "STRING")
    RETURN_NAMES = ("audio", "slug", "page_url", "peak_ms", "rms_dbfs", "results_json")
    FUNCTION = "run"
    CATEGORY = "audio/SFXMint"

    def run(
        self,
        query: str,
        category: str,
        result_index: int,
        max_duration_ms: int,
        loop_only: bool,
        trimmed: bool,
        download_audio: bool,
        api_key: str = "",
    ) -> Tuple[Any, str, str, int, float, str]:
        params: Dict[str, str] = {"response": "structured", "limit": "20", "via": "comfyui"}
        q = (query or "").strip()
        if q:
            params["q"] = q
        if category and category != "all":
            params["category"] = category
        elif not q:
            params["category"] = "retro-game"
        if max_duration_ms > 0:
            params["max_duration_ms"] = str(max_duration_ms)
        if loop_only:
            params["loop"] = "true"

        data = _http_json(f"/api/v1/search?{urllib.parse.urlencode(params)}")
        items: List[Dict[str, Any]] = list(data.get("candidates") or []) + list(data.get("closest") or [])
        if not items:
            return (_silent_audio(), "", f"{ORIGIN}/search", 0, -18.0, json.dumps(data, ensure_ascii=False))

        pick = items[min(max(0, result_index), len(items) - 1)]
        slug = str(pick.get("slug") or "")
        page_url = str(pick.get("page_url") or f"{ORIGIN}/sounds/{slug}")
        acoustics = pick.get("acoustics") or {}
        peak_ms = int(acoustics.get("peak_ms") or 0)
        rms_dbfs = float(acoustics.get("rms_dbfs") if acoustics.get("rms_dbfs") is not None else -18.0)

        key = _resolve_key(api_key)
        if download_audio and key and SLUG_RE.match(slug):
            dl_url = f"{ORIGIN}/dl/{slug}.wav{'?trim=1&via=comfyui' if trimmed else '?via=comfyui'}"
            wav_bytes = _http_request(dl_url, api_key=key)
            audio = decode_wav_to_audio(wav_bytes)
        elif download_audio and not key:
            raise RuntimeError(
                f"Found CC0 sound '{slug}' ({page_url}). To download WAV directly into ComfyUI, set api_key or SFXMINT_API_KEY (free key at {ORIGIN}/dashboard/keys), or set download_audio=False for keyless search."
            )
        else:
            audio = _silent_audio()

        compact = [
            {
                "slug": it.get("slug"),
                "title": it.get("title"),
                "duration_ms": it.get("trimmed_ms") or it.get("duration_ms"),
                "peak_ms": (it.get("acoustics") or {}).get("peak_ms"),
                "mp3_url": it.get("mp3_url"),
                "page_url": it.get("page_url"),
                "license": "CC0-1.0",
            }
            for it in items[:10]
        ]
        return (audio, slug, page_url, peak_ms, rms_dbfs, json.dumps(compact, ensure_ascii=False))


class SFXMintSearchBGM:
    """Search 532 CC0 1.0 seamless looping BGM tracks on SFXMint."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "query": ("STRING", {"default": "", "multiline": False}),
                "collection": (MUSIC_COLLECTIONS, {"default": "all"}),
                "result_index": ("INT", {"default": 0, "min": 0, "max": 29}),
                "loop_only": ("BOOLEAN", {"default": True}),
                "variant": (["loop", "full"], {"default": "loop"}),
                "download_audio": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "api_key": ("STRING", {"default": "", "multiline": False}),
            },
        }

    RETURN_TYPES = ("AUDIO", "STRING", "FLOAT", "STRING", "STRING")
    RETURN_NAMES = ("audio", "slug", "bpm", "page_url", "tracks_json")
    FUNCTION = "run"
    CATEGORY = "audio/SFXMint"

    def run(
        self,
        query: str,
        collection: str,
        result_index: int,
        loop_only: bool,
        variant: str,
        download_audio: bool,
        api_key: str = "",
    ) -> Tuple[Any, str, float, str, str]:
        params: Dict[str, str] = {"limit": "20", "via": "comfyui"}
        if (query or "").strip():
            params["q"] = query.strip()
        if collection and collection != "all":
            params["collection"] = collection
        if loop_only:
            params["loop_only"] = "true"

        data = _http_json(f"/api/v1/music?{urllib.parse.urlencode(params)}")
        tracks: List[Dict[str, Any]] = list(data.get("tracks") or [])
        if not tracks:
            return (_silent_audio(), "", 0.0, f"{ORIGIN}/free-music", json.dumps(data, ensure_ascii=False))

        pick = tracks[min(max(0, result_index), len(tracks) - 1)]
        slug = str(pick.get("slug") or "")
        bpm = float(pick.get("bpm") or 0.0)
        page_url = str(pick.get("collection_url") or f"{ORIGIN}/free-music")

        key = _resolve_key(api_key)
        if download_audio and key and SLUG_RE.match(slug):
            dl_variant = "loop" if variant == "loop" and pick.get("has_loop", True) else "full"
            dl_url = f"{ORIGIN}/dl/music/{dl_variant}/{slug}.wav?via=comfyui"
            wav_bytes = _http_request(dl_url, api_key=key)
            audio = decode_wav_to_audio(wav_bytes)
        elif download_audio and not key:
            raise RuntimeError(
                f"Found CC0 BGM '{slug}' ({page_url}). Set api_key or SFXMINT_API_KEY (free key at {ORIGIN}/dashboard/keys) to download WAV, or set download_audio=False for keyless browsing."
            )
        else:
            audio = _silent_audio()

        compact = [
            {
                "slug": t.get("slug"),
                "title": t.get("title"),
                "collection": t.get("collection"),
                "bpm": t.get("bpm"),
                "has_loop": t.get("has_loop"),
                "mp3_url": t.get("mp3_url"),
                "license": "CC0-1.0",
            }
            for t in tracks[:10]
        ]
        return (audio, slug, bpm, page_url, json.dumps(compact, ensure_ascii=False))


class SFXMintGenerateAudio:
    """Generate custom AI SFX, looping ambience, or 30s 48 kHz seamless BGM with SFXMint credits."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"default": "crisp sci-fi laser blast with metallic tail", "multiline": True}),
                "kind": (["sound", "ambience", "music"], {"default": "sound"}),
                "duration_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 30.0, "step": 0.5}),
                "loop": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "api_key": ("STRING", {"default": "", "multiline": False}),
            },
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "order_id")
    FUNCTION = "run"
    CATEGORY = "audio/SFXMint"

    def run(
        self,
        prompt: str,
        kind: str,
        duration_seconds: float,
        loop: bool,
        api_key: str = "",
    ) -> Tuple[Any, str]:
        key = _resolve_key(api_key)
        if not key:
            raise RuntimeError(f"SFXMint AI generation requires an API key ({ORIGIN}/dashboard/keys).")

        body: Dict[str, Any] = {
            "prompt": prompt.strip(),
            "kind": kind,
            "variations": 1,
            "sample_rate": 48000,
            "source": "api",
        }
        if kind == "music":
            body["duration_s"] = 30
            body["loop"] = True
        else:
            if duration_seconds > 0:
                body["duration_s"] = duration_seconds
            body["loop"] = True if kind == "ambience" else bool(loop)

        created = _http_json("/api/v1/orders", method="POST", payload=body, api_key=key)
        order_id = str(created.get("order_id") or "")
        if not ORDER_ID_RE.match(order_id):
            raise RuntimeError("SFXMint did not return a valid order id.")

        take = _poll_order(order_id, key)
        raw_url = (take.get("loop_url") if kind == "music" and take.get("loop_url") else take.get("url")) or ""
        target_url = raw_url if raw_url.startswith("https://") else f"{ORIGIN}{raw_url}"
        wav_bytes = _http_request(target_url)
        return (decode_wav_to_audio(wav_bytes), order_id)


class SFXMintGenerateVoice:
    """Generate character voiceover or narration with SFXMint (supports locked voices via reference_order_id)."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "text": ("STRING", {"default": "Round one. Ready? Fight!", "multiline": True}),
                "voice": (VOICE_PRESETS, {"default": "narrator"}),
                "emotion": (VOICE_EMOTIONS, {"default": "neutral"}),
                "language": ("STRING", {"default": "auto", "multiline": False}),
            },
            "optional": {
                "voice_description": ("STRING", {"default": "", "multiline": False}),
                "reference_order_id": ("STRING", {"default": "", "multiline": False}),
                "api_key": ("STRING", {"default": "", "multiline": False}),
            },
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "order_id")
    FUNCTION = "run"
    CATEGORY = "audio/SFXMint"

    def run(
        self,
        text: str,
        voice: str,
        emotion: str,
        language: str,
        voice_description: str = "",
        reference_order_id: str = "",
        api_key: str = "",
    ) -> Tuple[Any, str]:
        key = _resolve_key(api_key)
        if not key:
            raise RuntimeError(f"SFXMint voice generation requires an API key ({ORIGIN}/dashboard/keys).")

        body: Dict[str, Any] = {
            "kind": "voice",
            "text": text.strip(),
            "voice": voice,
            "emotion": emotion,
            "language": (language or "auto").strip(),
            "variations": 1,
            "sample_rate": 48000,
            "source": "api",
        }
        if voice_description.strip():
            body["voice_description"] = voice_description.strip()
        if reference_order_id.strip():
            body["reference_order_id"] = reference_order_id.strip()

        created = _http_json("/api/v1/orders", method="POST", payload=body, api_key=key)
        order_id = str(created.get("order_id") or "")
        if not ORDER_ID_RE.match(order_id):
            raise RuntimeError("SFXMint did not return a valid voice order id.")

        take = _poll_order(order_id, key)
        raw_url = take.get("url") or ""
        target_url = raw_url if raw_url.startswith("https://") else f"{ORIGIN}{raw_url}"
        wav_bytes = _http_request(target_url)
        return (decode_wav_to_audio(wav_bytes), order_id)


NODE_CLASS_MAPPINGS = {
    "SFXMintSearchSFX": SFXMintSearchSFX,
    "SFXMintSearchBGM": SFXMintSearchBGM,
    "SFXMintGenerateAudio": SFXMintGenerateAudio,
    "SFXMintGenerateVoice": SFXMintGenerateVoice,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SFXMintSearchSFX": "SFXMint Search CC0 SFX",
    "SFXMintSearchBGM": "SFXMint Search CC0 Looping BGM",
    "SFXMintGenerateAudio": "SFXMint AI Generate SFX / BGM",
    "SFXMintGenerateVoice": "SFXMint AI Generate Voice",
}
