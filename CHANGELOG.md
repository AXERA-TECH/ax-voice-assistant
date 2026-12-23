# Changelog

All notable changes to **AX Voice Assistant** are documented in this file.

## [0.2.1] - 2026-12-23

### Added
- GitHub Actions **CI** workflow (`.github/workflows/ci.yml`): shell/Python/JS syntax checks, repository hygiene & sanitization gates, version consistency checks, unit & WebSocket integration tests, live FastAPI/WebSocket smoke test, and release tarball build verification.
- GitHub Actions **Release** workflow (`.github/workflows/release.yml`) and `scripts/package.sh` to automatically build and publish `ax-voice-assistant-<VERSION>.tar.gz` with SHA256 checksum on `v*` tags.
- `THIRD_PARTY_NOTICES.md`, `CHANGELOG.md`, and complete **License, Acknowledgements, Related Projects & Hugging Face Model Download Links** in `README.md`.

### Highlights (Included in First Public Release)
- **100% offline AX8860P real-time voice assistant** running **Silero VAD v6.3 + Qwen3-ASR-1.7B + Qwen3.6-35B-A3B (NVFP4, 256K context) + VoxCPM2 (48 kHz streaming TTS)** simultaneously in `32.01 / 48.00 GiB` CMM.
- **Interactive Smart-Home Sandbox** (4 rooms, 10 devices, 5 scenes, reminders & real-time tool logs via Qwen3.6 Function Calling) + natural casual chat & **long-form TTS streaming** (250–400+ chars / 56–85s continuous 48 kHz PCM audio).
- **Hands-free Continuous Mode + Wake-Word Mode (`小爱同学`) + Full-Playback Mid-Speech Barge-In**.
- **VoxCPM2 Female/Male Dual Voices** with normalized 16 kHz references & exact `ref_text` continuation cloning for tight speaker timbre consistency.
- Verified with **100-turn daily-life + long-TTS stress test** (`100/100 PASS`, `20,252` tokens accumulated, `39.2 min` audio, `0.0%` clipping, `+0.00 GiB` T50→T100 CMM drift).

## [0.2.0] - 2026-12-23

### Changed
- Renamed project to `ax-voice-assistant` and sanitized all configs, reports, and deploy scripts for public release.
- Upgraded `Qwen3.6-35B-A3B` service to full **256K context (`-c 262144`)** and expanded session history retention to 160 turns / 320K chars.
- Enabled long-form TTS streaming (`llm_max_tokens=1536`, `max_steps` ceiling 240, full-playback barge-in window tracking).
- Enabled VoxCPM2 `ref_text` continuation cloning with peak-normalized reference clips (`zh_female.wav`, `zh_male.wav`), improved sentence chunk minimum lengths, and stripped rare stray `</think>` tags.
- Added automatic ONNX Runtime preference in `StreamingVAD` when `onnxruntime` is installed.

## [0.1.0] - 2026-12-23

### Added
- Initial fully offline AX8860P real-time voice assistant prototype with Silero VAD v6.3, Qwen3-ASR-1.7B, Qwen3.6-35B-A3B NVFP4, VoxCPM2 streaming 48 kHz TTS, browser AudioWorklet Web UI, Smart-Home sandbox, and unit/E2E test suites.
