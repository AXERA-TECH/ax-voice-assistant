from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

# Silero VAD v6 operates on fixed 512-sample (32ms) windows at 16 kHz.
VAD_WINDOW_SAMPLES = 512
VAD_SAMPLE_RATE = 16000


class _SileroModelHolder:
    """Process-wide lazy Silero VAD loader with thread-safe fallback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self._available = False
        self._torch = None
        self._load_fn = None

    def create_instance(self):
        with self._lock:
            if not self._loaded:
                self._loaded = True
                try:
                    import torch  # type: ignore
                    from silero_vad import load_silero_vad  # type: ignore

                    self._torch = torch
                    self._load_fn = load_silero_vad
                    self._available = True
                except Exception as exc:
                    logger.warning("Silero VAD unavailable (%s); falling back to RMS energy VAD", exc)
                    self._available = False
        if not self._available or self._load_fn is None:
            return None, None
        try:
            import onnxruntime  # noqa: F401
            return self._load_fn(onnx=True), self._torch
        except Exception:
            return self._load_fn(), self._torch


_SILERO = _SileroModelHolder()


@dataclass
class VADEvent:
    kind: str  # "speech_start" | "barge_in" | "utterance"
    audio: np.ndarray | None = None  # float32 16kHz mono for "utterance"
    duration_s: float = 0.0
    speech_prob: float = 0.0


class StreamingVAD:
    """Real-time 16 kHz streaming VAD with Silero v6 + barge-in support.

    Feed arbitrary-length float32 mono 16 kHz chunks via `feed(chunk, is_speaking=...)`.
    Returns a list of `VADEvent`s:
      - `barge_in`: emitted when user speaks firmly while `is_speaking=True`
      - `speech_start`: emitted when a new user utterance starts
      - `utterance`: emitted with the complete pre-rolled float32 16 kHz segment
        once silence exceeds `silence_ms` (or max duration reached).
    """

    def __init__(
        self,
        *,
        threshold: float = 0.50,
        barge_in_threshold: float = 0.72,
        barge_in_rms: float = 0.022,
        min_speech_ms: int = 220,
        barge_in_ms: int = 160,
        silence_ms: int = 480,
        pre_roll_ms: int = 280,
        max_utterance_s: float = 18.0,
        use_silero: bool = True,
    ) -> None:
        self.threshold = float(threshold)
        self.barge_in_threshold = float(barge_in_threshold)
        self.barge_in_rms = float(barge_in_rms)
        self.min_speech_frames = max(2, int(round(min_speech_ms / 32.0)))
        self.barge_in_frames = max(2, int(round(barge_in_ms / 32.0)))
        self.silence_frames = max(4, int(round(silence_ms / 32.0)))
        self.pre_roll_frames = max(2, int(round(pre_roll_ms / 32.0)))
        self.max_frames = max(32, int(round(max_utterance_s * 1000.0 / 32.0)))

        self._model = None
        self._torch = None
        if use_silero:
            self._model, self._torch = _SILERO.create_instance()
        self.backend = "silero-vad" if self._model is not None else "energy-rms"

        self._pending = np.zeros(0, dtype=np.float32)
        self._pre_roll: deque[np.ndarray] = deque(maxlen=self.pre_roll_frames)
        self._speech_buf: list[np.ndarray] = []
        self._in_speech = False
        self._speech_streak = 0
        self._silence_streak = 0
        self._barge_streak = 0
        self._emitted_start = False

    def reset(self) -> None:
        self._pending = np.zeros(0, dtype=np.float32)
        self._pre_roll.clear()
        self._speech_buf.clear()
        self._in_speech = False
        self._speech_streak = 0
        self._silence_streak = 0
        self._barge_streak = 0
        self._emitted_start = False
        if self._model is not None and hasattr(self._model, "reset_states"):
            try:
                self._model.reset_states()
            except Exception:
                pass

    def _frame_prob(self, frame: np.ndarray) -> tuple[float, float]:
        rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        if self._model is not None and self._torch is not None:
            with self._torch.no_grad():
                tensor = self._torch.from_numpy(frame)
                prob = float(self._model(tensor, VAD_SAMPLE_RATE).item())
            return prob, rms
        # Pure-RMS fallback (for host unit tests without torch/silero)
        prob = min(1.0, rms / 0.04)
        return prob, rms

    def feed(self, pcm_f32: np.ndarray, *, is_speaking: bool = False) -> list[VADEvent]:
        if pcm_f32.size == 0:
            return []
        if self._pending.size > 0:
            buf = np.concatenate([self._pending, pcm_f32])
        else:
            buf = pcm_f32
        events: list[VADEvent] = []
        offset = 0
        n = buf.size
        while offset + VAD_WINDOW_SAMPLES <= n:
            frame = np.ascontiguousarray(buf[offset : offset + VAD_WINDOW_SAMPLES], dtype=np.float32)
            offset += VAD_WINDOW_SAMPLES
            ev = self._process_frame(frame, is_speaking=is_speaking)
            if ev:
                events.extend(ev)
                # Once barge-in triggers, caller immediately stops playback; switch to normal mode
                if any(e.kind == "barge_in" for e in ev):
                    is_speaking = False
        self._pending = buf[offset:].copy() if offset < n else np.zeros(0, dtype=np.float32)
        return events

    def flush(self) -> VADEvent | None:
        """Force-emit any active speech buffer (e.g. when user releases push-to-talk)."""
        if not self._speech_buf:
            self.reset()
            return None
        audio = np.concatenate(self._speech_buf)
        dur = audio.size / float(VAD_SAMPLE_RATE)
        self.reset()
        if dur < 0.18:
            return None
        return VADEvent(kind="utterance", audio=audio, duration_s=dur)

    def _process_frame(self, frame: np.ndarray, *, is_speaking: bool) -> list[VADEvent]:
        prob, rms = self._frame_prob(frame)
        events: list[VADEvent] = []

        if is_speaking and not self._in_speech:
            self._pre_roll.append(frame)
            if prob >= self.barge_in_threshold and rms >= self.barge_in_rms:
                self._barge_streak += 1
                if self._barge_streak >= self.barge_in_frames:
                    self._in_speech = True
                    self._emitted_start = True
                    self._speech_streak = self._barge_streak
                    self._silence_streak = 0
                    self._barge_streak = 0
                    self._speech_buf = list(self._pre_roll)
                    self._pre_roll.clear()
                    events.append(VADEvent(kind="barge_in", speech_prob=prob))
                    events.append(VADEvent(kind="speech_start", speech_prob=prob))
            else:
                self._barge_streak = 0
            return events

        is_voice = prob >= self.threshold and rms >= 0.004

        if not self._in_speech:
            self._pre_roll.append(frame)
            if is_voice:
                self._speech_streak += 1
                if self._speech_streak >= 2:
                    self._in_speech = True
                    self._silence_streak = 0
                    self._speech_buf = list(self._pre_roll)
                    self._pre_roll.clear()
            else:
                self._speech_streak = 0
            return events

        # Currently inside an active speech segment
        self._speech_buf.append(frame)
        if is_voice:
            self._speech_streak += 1
            self._silence_streak = 0
            if not self._emitted_start and self._speech_streak >= self.min_speech_frames:
                self._emitted_start = True
                events.append(VADEvent(kind="speech_start", speech_prob=prob))
        else:
            self._silence_streak += 1

        reached_end = self._silence_streak >= self.silence_frames
        reached_max = len(self._speech_buf) >= self.max_frames
        if reached_end or reached_max:
            total_speech = self._speech_streak
            audio = np.concatenate(self._speech_buf)
            self._speech_buf.clear()
            self._in_speech = False
            self._speech_streak = 0
            self._silence_streak = 0
            self._barge_streak = 0
            self._emitted_start = False
            if self._model is not None and hasattr(self._model, "reset_states"):
                try:
                    self._model.reset_states()
                except Exception:
                    pass
            if total_speech >= self.min_speech_frames:
                dur = audio.size / float(VAD_SAMPLE_RATE)
                events.append(VADEvent(kind="utterance", audio=audio, duration_s=dur, speech_prob=prob))
        return events
