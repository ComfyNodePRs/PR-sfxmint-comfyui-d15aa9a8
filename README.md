# SFXMint Audio Nodes for ComfyUI

Official [SFXMint](https://sfxmint.com) custom nodes for [ComfyUI](https://github.com/Comfy-Org/ComfyUI) — zero extra Python dependencies, native `AUDIO` tensor output.

## Nodes included

| Node | Key needed | What it does |
| --- | --- | --- |
| **SFXMint Search CC0 SFX** | Search: No · Download WAV: Free-to-start Key | Semantic search across **12,400+ CC0 1.0 sound effects**, returning `AUDIO` (silence-trimmed `?trim=1` WAV), `slug`, `page_url`, `peak_ms`, `rms_dbfs`, and `results_json`. |
| **SFXMint Search CC0 Looping BGM** | Search: No · Download WAV: Free-to-start Key | Browse **532 seamless looping CC0 BGM tracks** by genre/mood, returning gapless loop `AUDIO` tensor and `bpm`. |
| **SFXMint AI Generate SFX / BGM** | Yes (credits) | Generate custom 48 kHz AI sound effects, looping ambience beds, or 30s seamless looping instrumental BGM. |
| **SFXMint AI Generate Voice** | Yes (credits) | Generate narration or character dialogue with 10 presets, natural-language voice design, or **locked character voices** by wiring `order_id -> reference_order_id` between nodes. |

## Install

### Via ComfyUI-Manager
Search **SFXMint Audio** (or install via Git URL `https://github.com/sfxmint/sfxmint-comfyui`).

### Manual
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/sfxmint/sfxmint-comfyui.git
```

Set `SFXMINT_API_KEY` in your environment (or paste it into the optional `api_key` input on any node). Create a free-to-start key at [sfxmint.com/dashboard/keys](https://sfxmint.com/dashboard/keys).

## License

Apache-2.0 for node code. SFXMint public library audio is CC0 1.0; AI-generated audio follows [SFXMint Terms](https://sfxmint.com/terms).
