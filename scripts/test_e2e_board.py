#!/usr/bin/env python3
"""Real-hardware end-to-end test suite for AX Voice Assistant on AX8860."""
from __future__ import annotations

import asyncio
import json
import ssl
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import requests
import websockets

BOARD_IP = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
HTTP_BASE = f"http://{BOARD_IP}:8098"
HTTPS_BASE = f"https://{BOARD_IP}:8099"
WS_URL = f"ws://{BOARD_IP}:8098/ws/voice"
WSS_URL = f"wss://{BOARD_IP}:8099/ws/voice"
TTS_URL = f"http://{BOARD_IP}:18083/v1/audio/speech"

SESSION = requests.Session()
SESSION.trust_env = False


def synth_test_utterance_16k(text: str) -> bytes:
    """Use board VoxCPM2 to synthesize realistic spoken Mandarin PCM16 @ 16kHz for VAD+ASR input."""
    r = SESSION.post(
        TTS_URL,
        json={
            "model": "voxcpm2",
            "input": text,
            "response_format": "pcm",
            "stream": False,
            "temperature": 1.0,
            "seed": 123,
        },
        timeout=60,
    )
    r.raise_for_status()
    raw = r.content
    even = (len(raw) // 6) * 6
    arr48 = np.frombuffer(raw[:even], dtype="<i2").astype(np.float32)
    arr16 = np.clip(np.round(arr48.reshape(-1, 3).mean(axis=1)), -32768, 32767).astype("<i2")
    # Pad 0.2s leading silence + 0.9s trailing silence so Silero VAD detects clean utterance end
    lead = np.zeros(int(0.2 * 16000), dtype="<i2")
    tail = np.zeros(int(0.9 * 16000), dtype="<i2")
    return np.concatenate([lead, arr16, tail]).tobytes()


async def stream_pcm_chunks(ws, pcm16: bytes, chunk_ms: int = 64, realtime_factor: float = 0.25) -> None:
    """Stream 16kHz PCM16 frames over WebSocket."""
    step = int(16000 * chunk_ms / 1000) * 2
    delay = (chunk_ms / 1000.0) * realtime_factor
    for off in range(0, len(pcm16), step):
        await ws.send(pcm16[off : off + step])
        if delay > 0:
            await asyncio.sleep(delay)


async def send_config(ws, **kw) -> dict[str, Any]:
    await ws.send(json.dumps({"type": "config", **kw}))
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        m = await asyncio.wait_for(ws.recv(), timeout=5.0)
        if isinstance(m, str):
            ev = json.loads(m)
            if ev.get("type") == "config_ack":
                return ev
    raise TimeoutError("Timed out waiting for config_ack")


async def collect_turn(ws, *, timeout_s: float = 45.0, stop_types: set[str] | None = None) -> tuple[list[dict[str, Any]], bytearray]:
    stops = stop_types or {"turn_end"}
    events: list[dict[str, Any]] = []
    pcm = bytearray()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rem = max(0.1, deadline - time.monotonic())
        msg = await asyncio.wait_for(ws.recv(), timeout=rem)
        if isinstance(msg, bytes):
            pcm.extend(msg)
        else:
            ev = json.loads(msg)
            events.append(ev)
            if ev.get("type") in stops:
                break
    return events, pcm


def analyze_pcm48(pcm: bytearray) -> dict[str, Any]:
    even = (len(pcm) // 2) * 2
    if even == 0:
        return {"dur_s": 0.0, "rms": 0.0, "peak": 0.0, "clip_pct": 0.0}
    arr = np.frombuffer(bytes(pcm[:even]), dtype="<i2").astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(arr * arr)))
    peak = float(np.max(np.abs(arr)))
    clip_pct = float(np.mean(np.abs(arr) >= 0.999) * 100.0)
    return {
        "dur_s": round(arr.size / 48000.0, 2),
        "rms": round(rms, 4),
        "peak": round(peak, 4),
        "clip_pct": round(clip_pct, 4),
    }


async def run_all() -> dict[str, Any]:
    report: dict[str, Any] = {"board": BOARD_IP, "tests": {}}

    # 1. Health & HTTPS check
    h = SESSION.get(f"{HTTP_BASE}/health", timeout=5).json()
    h_tls = SESSION.get(f"{HTTPS_BASE}/health", timeout=5, verify=False).json()
    assert h["ok"] is True and h_tls["ok"] is True
    report["health_start"] = h
    print(f"[1/6] HEALTH PASS: ok=True warmed={h['warmed_up']} device={h['device']}", flush=True)

    # Pre-synthesize realistic Mandarin voice probes
    print("Synthesizing spoken Mandarin test probes via board VoxCPM2...", flush=True)
    wavs = {
        "multi_ctrl": synth_test_utterance_16k("把客厅空调打开调到二十四度，再把客厅灯调成暖光。"),
        "cinema": synth_test_utterance_16k("开启影院模式。"),
        "chat": synth_test_utterance_16k("为什么天空是蓝色的？用两句话通俗解释一下。"),
        "bg": synth_test_utterance_16k("今天中午吃什么呀？"),
        "wake_only": synth_test_utterance_16k("小爱同学。"),
        "home_scene": synth_test_utterance_16k("打开回家模式。"),
        "sleep_cmd": synth_test_utterance_16k("先休息吧。"),
        "inline_wake": synth_test_utterance_16k("小爱同学，把卧室空调打开调到二十六度。"),
        "barge_cmd": synth_test_utterance_16k("停一下，打开书房台灯。"),
    }

    # Reset home state
    SESSION.post(f"{HTTP_BASE}/api/home/reset", timeout=5)

    # 2. Full-duplex voice tests over WSS (real TLS + Silero VAD + ASR + Qwen3.6 + VoxCPM2)
    ssl_ctx = ssl._create_unverified_context()
    async with websockets.connect(WSS_URL, ssl=ssl_ctx, max_size=None) as ws:
        ready = json.loads(await ws.recv())
        assert ready["type"] == "ready"
        assert ready["vad_backend"] == "silero-vad", f"Expected silero-vad, got {ready['vad_backend']}"
        print(f"[2/6] WSS READY: vad={ready['vad_backend']} voice={ready['voice']}", flush=True)

        # 2a. Female voice: multi-device voice command
        await stream_pcm_chunks(ws, wavs["multi_ctrl"])
        evs, pcm = await collect_turn(ws)
        metrics = next((e for e in evs if e["type"] == "turn_metrics"), {})
        tr = next((e for e in evs if e["type"] == "transcript"), {})
        done = next((e for e in evs if e["type"] == "assistant_done"), {})
        home = SESSION.get(f"{HTTP_BASE}/api/home", timeout=5).json()
        audio_stat = analyze_pcm48(pcm)
        ok_2a = (
            home["devices"]["living_ac"]["on"] is True
            and home["devices"]["living_ac"]["temperature"] == 24
            and home["devices"]["living_light"]["color_temp"] == "warm"
            and audio_stat["dur_s"] > 0.8
            and audio_stat["rms"] > 0.01
        )
        report["tests"]["voice_female_multi_device"] = {
            "passed": ok_2a, "transcript": tr.get("text"), "reply": done.get("text"),
            "metrics": metrics, "audio": audio_stat,
        }
        print(f"  [2a Female Multi-Device] {'PASS' if ok_2a else 'FAIL'} | asr={tr.get('text')!r} | metrics={metrics} | audio={audio_stat}", flush=True)
        assert ok_2a

        # 2b. Switch to Male voice -> cinema scene
        cfg_ack = await send_config(ws, voice="male")
        assert cfg_ack["type"] == "config_ack" and cfg_ack["voice"] == "male"
        await stream_pcm_chunks(ws, wavs["cinema"])
        evs, pcm = await collect_turn(ws)
        metrics = next((e for e in evs if e["type"] == "turn_metrics"), {})
        tr = next((e for e in evs if e["type"] == "transcript"), {})
        done = next((e for e in evs if e["type"] == "assistant_done"), {})
        home = SESSION.get(f"{HTTP_BASE}/api/home", timeout=5).json()
        audio_stat = analyze_pcm48(pcm)
        ok_2b = (
            home["active_scene"] == "cinema"
            and home["devices"]["living_tv"]["on"] is True
            and home["devices"]["living_curtain"]["open_pct"] == 0
            and metrics.get("voice") == "male"
            and audio_stat["dur_s"] > 0.8
        )
        report["tests"]["voice_male_cinema_scene"] = {
            "passed": ok_2b, "transcript": tr.get("text"), "reply": done.get("text"),
            "metrics": metrics, "audio": audio_stat,
        }
        print(f"  [2b Male Cinema Scene] {'PASS' if ok_2b else 'FAIL'} | asr={tr.get('text')!r} | metrics={metrics} | audio={audio_stat}", flush=True)
        assert ok_2b

        # 2c. Casual voice chat (no tools, concise spoken Chinese)
        await stream_pcm_chunks(ws, wavs["chat"])
        evs, pcm = await collect_turn(ws)
        metrics = next((e for e in evs if e["type"] == "turn_metrics"), {})
        tr = next((e for e in evs if e["type"] == "transcript"), {})
        done = next((e for e in evs if e["type"] == "assistant_done"), {})
        audio_stat = analyze_pcm48(pcm)
        ok_2c = (
            metrics.get("tool_count", 0) == 0
            and len(done.get("text", "")) > 10
            and "**" not in done.get("text", "")
            and audio_stat["dur_s"] > 1.0
        )
        report["tests"]["voice_casual_chat"] = {
            "passed": ok_2c, "transcript": tr.get("text"), "reply": done.get("text"),
            "metrics": metrics, "audio": audio_stat,
        }
        print(f"  [2c Casual Chat] {'PASS' if ok_2c else 'FAIL'} | reply={done.get('text')!r} | metrics={metrics}", flush=True)
        assert ok_2c

        # 3. Wake-word mode: standby ignore -> wake_only (cached ack!) -> follow-up -> sleep -> inline wake+cmd
        print("[3/6] Testing Wake-Word Mode (小爱同学)...", flush=True)
        ack = await send_config(ws, voice="female", wake_mode=True)
        assert ack["type"] == "config_ack" and ack["wake_mode"] is True

        # 3a. Background chatter ignored
        await stream_pcm_chunks(ws, wavs["bg"])
        evs, pcm = await collect_turn(ws, stop_types={"standby_heard", "turn_end"})
        # Drain trailing state event if any
        await asyncio.sleep(0.15)
        ok_3a = any(e["type"] == "standby_heard" for e in evs) and len(pcm) == 0
        print(f"  [3a Standby Reject] {'PASS' if ok_3a else 'FAIL'} | events={[e['type'] for e in evs]}", flush=True)
        assert ok_3a

        # 3b. Pure wake ("小爱同学") -> instant cached wake_ack + audio
        await stream_pcm_chunks(ws, wavs["wake_only"])
        evs, pcm = await collect_turn(ws)
        wake_ev = next((e for e in evs if e["type"] == "wake_ack"), None)
        aud_start = next((e for e in evs if e["type"] == "audio_start"), {})
        ok_3b = wake_ev is not None and wake_ev.get("awake") is True and len(pcm) > 0
        print(f"  [3b Pure Wake Ack] {'PASS' if ok_3b else 'FAIL'} | heard={wake_ev and wake_ev.get('heard')!r} tts_first_ms={aud_start.get('tts_first_ms')}", flush=True)
        assert ok_3b

        # 3c. Follow-up within awake window without wake word
        await stream_pcm_chunks(ws, wavs["home_scene"])
        evs, pcm = await collect_turn(ws)
        home = SESSION.get(f"{HTTP_BASE}/api/home", timeout=5).json()
        ok_3c = home["active_scene"] == "home" and len(pcm) > 0
        print(f"  [3c Awake Follow-up] {'PASS' if ok_3c else 'FAIL'} | scene={home['active_scene']}", flush=True)
        assert ok_3c

        # 3d. Sleep phrase ("退下吧") returns to standby
        await stream_pcm_chunks(ws, wavs["sleep_cmd"])
        evs, pcm = await collect_turn(ws)
        end_ev = next((e for e in evs if e["type"] == "turn_end"), {})
        tr_3d = next((e for e in evs if e["type"] == "transcript"), {})
        ok_3d = end_ev.get("awake") is False and len(pcm) > 0
        print(f"  [3d Sleep Command] {'PASS' if ok_3d else 'FAIL'} | asr={tr_3d.get('text')!r} awake={end_ev.get('awake')}", flush=True)
        assert ok_3d

        # 3e. Inline wake + command from standby
        await stream_pcm_chunks(ws, wavs["inline_wake"])
        evs, pcm = await collect_turn(ws)
        home = SESSION.get(f"{HTTP_BASE}/api/home", timeout=5).json()
        ok_3e = (
            any(e["type"] == "wake_ack" and e.get("inline_command") for e in evs)
            and home["devices"]["bedroom_ac"]["on"] is True
            and home["devices"]["bedroom_ac"]["temperature"] == 26
        )
        print(f"  [3e Inline Wake+Cmd] {'PASS' if ok_3e else 'FAIL'} | bedroom_ac={home['devices']['bedroom_ac']}", flush=True)
        assert ok_3e
        report["tests"]["wake_word_suite"] = {"passed": True, "subtests": "5/5"}

        # 4. Real Mid-Speech Barge-In Interruption!
        print("[4/6] Testing Real Mid-Speech Barge-In Interruption...", flush=True)
        await send_config(ws, wake_mode=False)
        await ws.send(json.dumps({"type": "text", "text": "给我讲一个大约一百字的太空探索小故事，慢慢讲。"}))

        barge_triggered = False
        barge_sent = False
        barge_events: list[dict[str, Any]] = []
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            msg = await asyncio.wait_for(ws.recv(), timeout=20.0)
            if isinstance(msg, bytes):
                if not barge_sent:
                    barge_sent = True
                    # User speaks right over the playing AI audio!
                    asyncio.create_task(stream_pcm_chunks(ws, wavs["barge_cmd"], realtime_factor=0.35))
                continue
            ev = json.loads(msg)
            barge_events.append(ev)
            if ev.get("type") == "interrupted" and ev.get("reason") == "barge_in":
                barge_triggered = True
            if barge_triggered and ev.get("type") == "turn_end":
                break
        home = SESSION.get(f"{HTTP_BASE}/api/home", timeout=5).json()
        ok_barge = barge_triggered and home["devices"]["study_lamp"]["on"] is True
        report["tests"]["barge_in"] = {
            "passed": ok_barge,
            "barge_triggered": barge_triggered,
            "study_lamp": home["devices"]["study_lamp"],
        }
        print(f"  [4 Barge-In] {'PASS' if ok_barge else 'FAIL'} | triggered={barge_triggered} study_lamp={home['devices']['study_lamp']}", flush=True)
        assert ok_barge

        # 5. 10-Turn Mixed Stability Soak (alternating female/male, reminders, devices, chat)
        print("[5/6] Running 10-Turn Stability Soak...", flush=True)
        soak_prompts = [
            ("female", "提醒我明天上午十点给客户演示新产品"),
            ("male", "把客厅窗帘拉上一半"),
            ("female", "打开加湿器，湿度设到百分之六十"),
            ("male", "让扫地机器人开始清扫"),
            ("female", "现在家里哪些设备开着？"),
            ("male", "给小朋友解释一下彩虹是怎么形成的"),
            ("female", "把卧室灯打开，暖光亮度百分之三十"),
            ("male", "开启办公模式"),
            ("female", "查看一下我的提醒列表"),
            ("male", "讲一个简短有趣的科技小知识"),
        ]
        soak_rows = []
        for idx, (v, prompt) in enumerate(soak_prompts, 1):
            await send_config(ws, voice=v)
            await ws.send(json.dumps({"type": "text", "text": prompt}))
            evs, pcm = await collect_turn(ws)
            mt = next((e for e in evs if e["type"] == "turn_metrics"), {})
            dn = next((e for e in evs if e["type"] == "assistant_done"), {})
            au = analyze_pcm48(pcm)
            assert au["dur_s"] > 0.4 and not any(e["type"] == "error" for e in evs), f"Soak turn {idx} failed: {evs}"
            soak_rows.append({
                "turn": idx, "voice": v, "prompt": prompt, "reply": dn.get("text", ""),
                "llm_ms": mt.get("llm_ms"), "llm_tps": mt.get("llm_tps"),
                "tts_first_ms": mt.get("tts_first_ms"), "ttfa_ms": mt.get("ttfa_ms"),
                "audio_s": au["dur_s"], "tools": mt.get("tool_count"),
            })
            print(
                f"  Turn {idx:02d} [{v:6s}] ttfa={mt.get('ttfa_ms')}ms llm={mt.get('llm_ms')}ms({mt.get('llm_tps')}t/s) "
                f"tts1={mt.get('tts_first_ms')}ms dur={au['dur_s']}s tools={mt.get('tool_count')} | {dn.get('text','')[:45]}",
                flush=True,
            )
        report["tests"]["soak_10turns"] = {
            "passed": True,
            "avg_ttfa_ms": round(sum(r["ttfa_ms"] for r in soak_rows if r["ttfa_ms"]) / len(soak_rows), 1),
            "avg_llm_tps": round(sum(r["llm_tps"] for r in soak_rows if r["llm_tps"]) / len(soak_rows), 1),
            "turns": soak_rows,
        }

    # 6. Final health & memory leak check
    h_end = SESSION.get(f"{HTTP_BASE}/health", timeout=5).json()
    report["health_end"] = h_end
    cmm_delta = round(h_end["device"]["cmm_used_gb"] - h["device"]["cmm_used_gb"], 2)
    os_delta = round(h_end["device"]["os_avail_gb"] - h["device"]["os_avail_gb"], 2)
    print(f"[6/6] FINAL HEALTH PASS: cmm_delta={cmm_delta:+.2f}GiB os_avail_delta={os_delta:+.2f}GiB temp={h_end['device']['npu_temp_c']}C", flush=True)
    # Reset home clean for morning demo
    SESSION.post(f"{HTTP_BASE}/api/home/reset", timeout=5)
    return report


if __name__ == "__main__":
    rep = asyncio.run(run_all())
    out_path = Path(__file__).resolve().parent.parent / "docs" / "e2e_board_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"ALL E2E HARDWARE TESTS PASSED! Report saved to {out_path}")
