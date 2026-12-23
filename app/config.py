from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass
class Settings:
    root_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    asr_base: str = field(default_factory=lambda: os.environ.get("AX_ASR_BASE", "http://127.0.0.1:18081").rstrip("/"))
    llm_base: str = field(default_factory=lambda: os.environ.get("AX_LLM_BASE", "http://127.0.0.1:18082").rstrip("/"))
    tts_base: str = field(default_factory=lambda: os.environ.get("AX_TTS_BASE", "http://127.0.0.1:18083").rstrip("/"))
    stats_url: str = field(default_factory=lambda: os.environ.get("AX_STATS_URL", "http://127.0.0.1:8080/api/stats").rstrip("/"))
    asr_model: str = field(default_factory=lambda: os.environ.get("AX_ASR_MODEL", "default"))
    llm_model: str = field(default_factory=lambda: os.environ.get("AX_LLM_MODEL", "default"))
    tts_model: str = field(default_factory=lambda: os.environ.get("AX_TTS_MODEL", "voxcpm2"))

    # Audio & VAD
    in_sample_rate: int = 16000
    out_sample_rate: int = 48000
    tts_chunk_samples: int = field(default_factory=lambda: _env_int("AX_TTS_CHUNK_SAMPLES", 9600))  # 200ms @ 48kHz
    vad_threshold: float = field(default_factory=lambda: _env_float("AX_VAD_THRESHOLD", 0.50))
    vad_barge_in_threshold: float = field(default_factory=lambda: _env_float("AX_VAD_BARGE_IN_THRESHOLD", 0.72))
    vad_min_speech_ms: int = field(default_factory=lambda: _env_int("AX_VAD_MIN_SPEECH_MS", 220))
    vad_barge_in_ms: int = field(default_factory=lambda: _env_int("AX_VAD_BARGE_IN_MS", 160))
    vad_barge_in_rms: float = field(default_factory=lambda: _env_float("AX_VAD_BARGE_IN_RMS", 0.022))
    vad_silence_ms: int = field(default_factory=lambda: _env_int("AX_VAD_SILENCE_MS", 480))
    vad_max_utterance_s: float = field(default_factory=lambda: _env_float("AX_VAD_MAX_UTTERANCE_S", 18.0))
    vad_pre_roll_ms: int = field(default_factory=lambda: _env_int("AX_VAD_PRE_ROLL_MS", 280))

    # Interaction defaults
    default_voice: str = field(default_factory=lambda: os.environ.get("AX_DEFAULT_VOICE", "female"))
    default_wake_mode: bool = field(default_factory=lambda: _env_bool("AX_DEFAULT_WAKE_MODE", False))
    wake_window_seconds: float = field(default_factory=lambda: _env_float("AX_WAKE_WINDOW_S", 20.0))

    # LLM & NPU scheduling
    llm_temperature: float = field(default_factory=lambda: _env_float("AX_LLM_TEMP", 0.5))
    llm_max_tokens: int = field(default_factory=lambda: _env_int("AX_LLM_MAX_TOKENS", 1536))
    max_history_turns: int = field(default_factory=lambda: _env_int("AX_MAX_HISTORY_TURNS", 160))
    max_history_chars: int = field(default_factory=lambda: _env_int("AX_MAX_HISTORY_CHARS", 320000))
    tts_max_chunk_chars: int = field(default_factory=lambda: _env_int("AX_TTS_MAX_CHUNK_CHARS", 75))
    npu_serialize: bool = field(default_factory=lambda: _env_bool("AX_NPU_SERIALIZE", True))
    warmup_on_start: bool = field(default_factory=lambda: _env_bool("AX_WARMUP_ON_START", True))
    http_timeout: float = field(default_factory=lambda: _env_float("AX_HTTP_TIMEOUT", 180.0))

    @property
    def voices_dir(self) -> Path:
        custom = os.environ.get("AX_VOICES_DIR")
        return Path(custom) if custom else self.root_dir / "voices"

    @property
    def web_dir(self) -> Path:
        return self.root_dir / "web"


settings = Settings()
