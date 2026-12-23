from __future__ import annotations

import numpy as np

from app.vad import StreamingVAD


def _tone(seconds: float, amp: float = 0.25, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    return (amp * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)


def _silence(seconds: float, sr: int = 16000) -> np.ndarray:
    return np.zeros(int(seconds * sr), dtype=np.float32)


def test_vad_detects_utterance_and_barge_in() -> None:
    vad = StreamingVAD(use_silero=False, min_speech_ms=160, silence_ms=256, barge_in_ms=128)

    # 1. Normal utterance: silence -> speech -> silence
    ev1 = vad.feed(_silence(0.2))
    assert ev1 == []
    ev2 = vad.feed(_tone(0.6, amp=0.2))
    assert any(e.kind == "speech_start" for e in ev2)
    ev3 = vad.feed(_silence(0.5))
    utts = [e for e in ev3 if e.kind == "utterance"]
    assert len(utts) == 1
    assert utts[0].audio is not None and utts[0].duration_s >= 0.5

    # 2. Barge-in during AI speaking
    ev_quiet = vad.feed(_tone(0.3, amp=0.005), is_speaking=True)
    assert not any(e.kind == "barge_in" for e in ev_quiet)
    ev_loud = vad.feed(_tone(0.4, amp=0.25), is_speaking=True)
    assert any(e.kind == "barge_in" for e in ev_loud)
