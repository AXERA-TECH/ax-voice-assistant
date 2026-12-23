from __future__ import annotations

import json
import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.engines import EngineBundle, LLMStreamResult
from app.main import create_app
from app.smarthome import SmartHomeState


class _FakeASR:
    def health(self):
        return {"ok": True, "endpoint": "fake://asr"}

    def transcribe(self, audio_f32, sample_rate=16000, cancel_event=None):
        return "小爱同学，帮我打开影院模式", 42.0


class _FakeLLM:
    def health(self):
        return {"ok": True, "endpoint": "fake://llm"}

    def warmup(self):
        return 10.0

    def stream_chat(self, *, messages, tools=None, on_delta=None, cancel_event=None, register_abort=None, **kw):
        has_tool_result = any(m.get("role") == "tool" for m in messages)
        last_user = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        if "影院" in last_user and not has_tool_result:
            return LLMStreamResult(
                tool_calls=[{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "activate_scene", "arguments": json.dumps({"scene": "cinema"})},
                }],
                ttft_ms=50.0,
                total_ms=110.0,
                tps=80.0,
            )
        reply = "好的，已经为您开启影院模式，窗帘已拉上，客厅灯调成暖光。"
        if on_delta:
            for ch in reply:
                on_delta(ch)
        return LLMStreamResult(text=reply, ttft_ms=45.0, total_ms=140.0, tps=82.0)


class _FakeTTS:
    def health(self):
        return {"ok": True, "endpoint": "fake://tts"}

    def list_voices(self):
        return [
            {"id": "female", "label": "女声", "has_reference": True},
            {"id": "male", "label": "男声", "has_reference": True},
        ]

    def prewarm_acks(self):
        pass

    def get_cached_ack(self, voice, key):
        return b"\x00\x01" * 4800

    def synthesize_stream(self, text, *, voice="female", cancel_event=None, register_abort=None, on_first_chunk=None):
        if on_first_chunk:
            on_first_chunk(35.0)
        yield b"\x01\x00" * 4800
        yield b"\x02\x00" * 4800


class _FakeTempmon:
    def stats(self):
        return {"available": True, "cmm_used_gb": 27.9, "cmm_total_gb": 48.0, "npu_temp_c": 35.0}


def _make_fake_app():
    cfg = Settings(warmup_on_start=False)
    bundle = EngineBundle(cfg)
    bundle.asr = _FakeASR()
    bundle.llm = _FakeLLM()
    bundle.tts = _FakeTTS()
    bundle.tempmon = _FakeTempmon()
    return create_app(cfg, engines=bundle, home=SmartHomeState(), use_silero=False)


def test_http_endpoints_and_ws_full_turn() -> None:
    app = _make_fake_app()
    with TestClient(app) as client:
        assert client.get("/health").json()["ok"] is True
        assert client.get("/api/voices").json()["default"] == "female"
        assert "living_ac" in client.get("/api/home").json()["devices"]

        with client.websocket_connect("/ws/voice") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            assert ready["voice"] == "female"

            # Switch to male voice + wake mode
            ws.send_json({"type": "config", "voice": "male", "wake_mode": True})
            ack = ws.receive_json()
            assert ack["type"] == "config_ack"
            assert ack["voice"] == "male"
            assert ack["wake_mode"] is True

            # Send text turn with cinema scene tool call
            ws.send_json({"type": "text", "text": "帮我打开影院模式"})
            events = []
            pcm_bytes = 0
            while True:
                msg = ws.receive()
                if msg.get("bytes") is not None:
                    pcm_bytes += len(msg["bytes"])
                elif msg.get("text") is not None:
                    ev = json.loads(msg["text"])
                    events.append(ev)
                    if ev["type"] == "turn_end":
                        break
            types = [e["type"] for e in events]
            assert "transcript" in types
            assert "tool_call" in types
            assert "home_state" in types
            assert "assistant_done" in types
            assert "audio_start" in types
            assert "turn_metrics" in types
            assert pcm_bytes > 0
            assert client.get("/api/home").json()["active_scene"] == "cinema"

            # Audio voice turn through VAD -> FakeASR ("小爱同学，帮我打开影院模式")
            t = np.arange(int(0.5 * 16000), dtype=np.float32) / 16000.0
            tone = (0.25 * np.sin(2.0 * np.pi * 320.0 * t) * 32767.0).astype("<i2").tobytes()
            sil = np.zeros(int(0.7 * 16000), dtype="<i2").tobytes()
            ws.send_bytes(tone)
            ws.send_bytes(sil)
            voice_events = []
            while True:
                msg = ws.receive()
                if msg.get("text") is not None:
                    ev = json.loads(msg["text"])
                    voice_events.append(ev)
                    if ev["type"] == "turn_end":
                        break
            vtypes = [e["type"] for e in voice_events]
            assert "wake_ack" in vtypes
            assert "transcript" in vtypes
            assert "assistant_done" in vtypes
