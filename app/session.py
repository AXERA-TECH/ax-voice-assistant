from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading
import time
from typing import Any, Awaitable, Callable

import numpy as np

from .chunker import StreamingSentenceChunker, sanitize_for_speech
from .config import Settings, settings
from .engines import EngineBundle, SYSTEM_PROMPT
from .smarthome import SMART_HOME_TOOLS, SmartHomeState
from .vad import StreamingVAD
from .wakeword import WakeWordGate

logger = logging.getLogger(__name__)

SendJsonFn = Callable[[dict[str, Any]], Awaitable[None]]
SendBytesFn = Callable[[bytes], Awaitable[None]]


class VoiceSession:
    """One full-duplex real-time voice conversation session over WebSocket.

    Handles:
      - 16 kHz PCM16 mic frames -> Silero VAD -> Utterance / Barge-in events
      - Hands-free continuous dialogue OR '小爱同学' wake-word mode (+ 20s follow-up window)
      - Push-to-talk (PTT) & direct text input fallback
      - Qwen3-ASR -> Qwen3.6-35B-A3B (streaming + parallel smart-home tools) -> VoxCPM2 48 kHz PCM streaming
      - Instant barge-in cancellation of both LLM and VoxCPM2 HTTP sockets
    """

    def __init__(
        self,
        *,
        engines: EngineBundle,
        home: SmartHomeState,
        send_json: SendJsonFn,
        send_bytes: SendBytesFn,
        cfg: Settings | None = None,
        use_silero: bool = True,
    ) -> None:
        self.cfg = cfg or settings
        self.engines = engines
        self.home = home
        self._send_json = send_json
        self._send_bytes = send_bytes
        self._loop = asyncio.get_running_loop()

        self.voice: str = self.cfg.default_voice
        self.wake_gate = WakeWordGate(
            wake_mode=self.cfg.default_wake_mode,
            window_seconds=self.cfg.wake_window_seconds,
        )
        self.vad = StreamingVAD(
            threshold=self.cfg.vad_threshold,
            barge_in_threshold=self.cfg.vad_barge_in_threshold,
            barge_in_rms=self.cfg.vad_barge_in_rms,
            min_speech_ms=self.cfg.vad_min_speech_ms,
            barge_in_ms=self.cfg.vad_barge_in_ms,
            silence_ms=self.cfg.vad_silence_ms,
            pre_roll_ms=self.cfg.vad_pre_roll_ms,
            max_utterance_s=self.cfg.vad_max_utterance_s,
            use_silero=use_silero,
        )
        self.history: list[dict[str, Any]] = []

        self._ptt_active = False
        self._ptt_chunks: list[np.ndarray] = []
        self._turn_seq = 0
        self._active_lock = threading.Lock()
        self._active_cancel: threading.Event | None = None
        self._active_aborts: list[Callable[[], None]] = []
        self._active_task: asyncio.Task[Any] | None = None
        self._is_speaking = False
        self._playback_until_mono = 0.0
        self._closed = False

    def _emit_json_threadsafe(self, payload: dict[str, Any]) -> None:
        if self._closed:
            return
        try:
            asyncio.run_coroutine_threadsafe(self._send_json(payload), self._loop)
        except RuntimeError:
            pass

    def _emit_bytes_threadsafe(self, data: bytes) -> None:
        if self._closed:
            return
        try:
            fut = asyncio.run_coroutine_threadsafe(self._send_bytes(data), self._loop)
            fut.result(timeout=10.0)
        except Exception:
            pass

    def _register_abort(self, cancel_ev: threading.Event, fn: Callable[[], None]) -> None:
        with self._active_lock:
            if self._active_cancel is cancel_ev:
                self._active_aborts.append(fn)

    async def send_ready(self) -> None:
        await self._send_json({
            "type": "ready",
            "vad_backend": self.vad.backend,
            "voice": self.voice,
            "wake_mode": self.wake_gate.wake_mode,
            "awake": self.wake_gate.is_awake(),
            "voices": self.engines.tts.list_voices(),
            "home": self.home.snapshot(),
        })

    async def close(self) -> None:
        self._closed = True
        await self.interrupt(reason="disconnect", notify=False)

    async def interrupt(self, reason: str = "user", notify: bool = True) -> None:
        with self._active_lock:
            cancel_ev = self._active_cancel
            aborts = list(self._active_aborts)
            self._active_aborts.clear()
            self._is_speaking = False
            self._playback_until_mono = 0.0
        if cancel_ev is not None:
            cancel_ev.set()
        for fn in aborts:
            try:
                fn()
            except Exception:
                pass
        task = self._active_task
        if task is not None and not task.done():
            task.cancel()
        if notify and not self._closed:
            await self._send_json({
                "type": "interrupted",
                "reason": reason,
                "awake": self.wake_gate.is_awake(),
            })

    async def handle_json(self, msg: dict[str, Any]) -> None:
        mtype = str(msg.get("type") or "")
        if mtype == "config":
            if msg.get("voice") in ("female", "male"):
                self.voice = str(msg["voice"])
            if "wake_mode" in msg:
                self.wake_gate.set_wake_mode(bool(msg["wake_mode"]))
            if "vad_silence_ms" in msg:
                try:
                    ms = max(250, min(1500, int(msg["vad_silence_ms"])))
                    self.vad.silence_frames = max(4, int(round(ms / 32.0)))
                except (TypeError, ValueError):
                    pass
            await self._send_json({
                "type": "config_ack",
                "voice": self.voice,
                "wake_mode": self.wake_gate.wake_mode,
                "awake": self.wake_gate.is_awake(),
            })
        elif mtype == "interrupt":
            await self.interrupt(reason=str(msg.get("reason") or "button"))
        elif mtype == "reset_chat":
            await self.interrupt(reason="reset", notify=False)
            self.history.clear()
            self.vad.reset()
            if self.wake_gate.wake_mode:
                self.wake_gate.go_standby()
            await self._send_json({
                "type": "chat_reset",
                "awake": self.wake_gate.is_awake(),
            })
        elif mtype == "text":
            text = str(msg.get("text") or "").strip()
            if not text:
                return
            await self.interrupt(reason="new_text", notify=False)
            if self.wake_gate.wake_mode:
                self.wake_gate.keep_awake()
            self._launch_turn(text=text, audio=None, bypass_wake=bool(msg.get("bypass_wake", True)))
        elif mtype == "ptt_start":
            await self.interrupt(reason="ptt_start", notify=True)
            self._ptt_active = True
            self._ptt_chunks.clear()
            self.vad.reset()
            await self._send_json({"type": "state", "state": "listening", "detail": "按住说话中…"})
        elif mtype == "ptt_stop":
            self._ptt_active = False
            if self._ptt_chunks:
                audio = np.concatenate(self._ptt_chunks)
                self._ptt_chunks.clear()
                if audio.size / float(self.cfg.in_sample_rate) >= 0.18:
                    self._launch_turn(text=None, audio=audio, bypass_wake=True)
                    return
            await self._send_json({"type": "state", "state": "idle"})
        elif mtype == "home_patch":
            dev_id = str(msg.get("device_id") or "")
            patch = msg.get("patch") if isinstance(msg.get("patch"), dict) else {}
            ok, snap = self.home.apply_direct_patch(dev_id, patch)
            if ok:
                await self._send_json({"type": "home_state", "home": snap, "changed": [dev_id]})
        elif mtype == "home_scene":
            scene = str(msg.get("scene") or "")
            res, changed = self.home.execute_tool("activate_scene", {"scene": scene})
            if res.get("ok"):
                await self._send_json({"type": "home_state", "home": self.home.snapshot(), "changed": changed})
        elif mtype == "home_reset":
            snap = self.home.reset()
            await self._send_json({"type": "home_state", "home": snap, "changed": []})
        elif mtype == "ping":
            await self._send_json({"type": "pong", "awake": self.wake_gate.is_awake()})

    async def handle_audio_bytes(self, pcm16_bytes: bytes) -> None:
        if not pcm16_bytes:
            return
        even = (len(pcm16_bytes) // 2) * 2
        if even <= 0:
            return
        samples = np.frombuffer(pcm16_bytes[:even], dtype="<i2").astype(np.float32) / 32768.0

        if self._ptt_active:
            self._ptt_chunks.append(samples)
            return

        speaking_now = self._is_speaking or (time.monotonic() < self._playback_until_mono)
        events = self.vad.feed(samples, is_speaking=speaking_now)
        for ev in events:
            if ev.kind == "barge_in":
                await self.interrupt(reason="barge_in", notify=True)
                await self._send_json({"type": "state", "state": "listening", "detail": "检测到打断，正在聆听…"})
            elif ev.kind == "speech_start":
                await self._send_json({"type": "vad", "speaking": True, "prob": round(ev.speech_prob, 2)})
                await self._send_json({"type": "state", "state": "listening", "detail": "正在聆听…"})
            elif ev.kind == "utterance" and ev.audio is not None:
                await self._send_json({
                    "type": "vad",
                    "speaking": False,
                    "duration_s": round(ev.duration_s, 2),
                })
                # Start new turn cleanly (interrupt any stale processing)
                await self.interrupt(reason="new_utterance", notify=False)
                self._launch_turn(text=None, audio=ev.audio, bypass_wake=False)

    def _launch_turn(
        self,
        *,
        text: str | None,
        audio: np.ndarray | None,
        bypass_wake: bool,
    ) -> None:
        self._turn_seq += 1
        turn_id = self._turn_seq
        cancel_ev = threading.Event()
        with self._active_lock:
            self._active_cancel = cancel_ev
            self._active_aborts.clear()
        self._active_task = asyncio.create_task(
            self._run_turn_async(
                turn_id=turn_id,
                text=text,
                audio=audio,
                bypass_wake=bypass_wake,
                cancel_ev=cancel_ev,
            )
        )

    async def _run_turn_async(
        self,
        *,
        turn_id: int,
        text: str | None,
        audio: np.ndarray | None,
        bypass_wake: bool,
        cancel_ev: threading.Event,
    ) -> None:
        try:
            await asyncio.to_thread(
                self._run_turn_sync,
                turn_id,
                text,
                audio,
                bypass_wake,
                cancel_ev,
            )
        except asyncio.CancelledError:
            cancel_ev.set()
        except Exception as exc:
            if not cancel_ev.is_set():
                logger.exception("Turn %d failed", turn_id)
                await self._send_json({
                    "type": "error",
                    "turn_id": turn_id,
                    "message": str(exc),
                })
                await self._send_json({"type": "state", "state": "idle"})
        finally:
            with self._active_lock:
                if self._active_cancel is cancel_ev:
                    self._is_speaking = False

    def _stream_cached_or_tts_ack(
        self,
        *,
        turn_id: int,
        voice: str,
        ack_key: str,
        ack_text: str,
        cancel_ev: threading.Event,
    ) -> None:
        self._emit_json_threadsafe({
            "type": "state",
            "state": "speaking",
            "detail": ack_text,
        })
        self._emit_json_threadsafe({
            "type": "audio_start",
            "turn_id": turn_id,
            "sample_rate": self.cfg.out_sample_rate,
            "voice": voice,
            "tts_first_ms": 2.0,
        })
        with self._active_lock:
            if self._active_cancel is cancel_ev:
                self._is_speaking = True

        cached = self.engines.tts.get_cached_ack(voice, ack_key)
        total_bytes = 0
        chunk_bytes = self.cfg.tts_chunk_samples * 2
        if cached:
            for offset in range(0, len(cached), chunk_bytes):
                if cancel_ev.is_set():
                    return
                frame = cached[offset : offset + chunk_bytes]
                total_bytes += len(frame)
                self._emit_bytes_threadsafe(frame)
        else:
            for frame in self.engines.tts.synthesize_stream(
                ack_text,
                voice=voice,
                cancel_event=cancel_ev,
                register_abort=lambda fn: self._register_abort(cancel_ev, fn),
            ):
                if cancel_ev.is_set():
                    return
                total_bytes += len(frame)
                self._emit_bytes_threadsafe(frame)

        with self._active_lock:
            if self._active_cancel is cancel_ev:
                self._is_speaking = False
        self._emit_json_threadsafe({
            "type": "audio_end",
            "turn_id": turn_id,
            "samples": total_bytes // 2,
            "duration_s": round((total_bytes // 2) / float(self.cfg.out_sample_rate), 2),
        })

    def _run_turn_sync(
        self,
        turn_id: int,
        text: str | None,
        audio: np.ndarray | None,
        bypass_wake: bool,
        cancel_ev: threading.Event,
    ) -> None:
        turn_t0 = time.perf_counter()
        voice = self.voice
        asr_ms = 0.0

        # Stage 1: ASR (when input is audio)
        if audio is not None:
            self._emit_json_threadsafe({"type": "state", "state": "asr", "detail": "语音识别中…"})
            transcript, asr_ms = self.engines.asr.transcribe(
                audio, sample_rate=self.cfg.in_sample_rate, cancel_event=cancel_ev,
            )
            if cancel_ev.is_set():
                return
            if not transcript:
                self._emit_json_threadsafe({"type": "state", "state": "idle", "detail": "未识别到有效语音"})
                return
            raw_text = transcript
        else:
            raw_text = (text or "").strip()

        # Stage 2: Wake-word gate
        if not bypass_wake:
            decision = self.wake_gate.evaluate(raw_text)
            if decision.action == "ignore":
                self._emit_json_threadsafe({
                    "type": "standby_heard",
                    "text": raw_text,
                    "asr_ms": round(asr_ms, 1),
                    "awake": False,
                })
                self._emit_json_threadsafe({"type": "state", "state": "standby", "detail": "待机中，请说“小爱同学”唤醒"})
                return
            if decision.action == "wake_only":
                self._emit_json_threadsafe({
                    "type": "wake_ack",
                    "turn_id": turn_id,
                    "heard": raw_text,
                    "reply": "我在，请说。",
                    "asr_ms": round(asr_ms, 1),
                    "awake": True,
                    "awake_window_s": self.wake_gate.window_seconds,
                })
                self._stream_cached_or_tts_ack(
                    turn_id=turn_id, voice=voice, ack_key="wake", ack_text="我在，请说。", cancel_ev=cancel_ev,
                )
                self._emit_json_threadsafe({
                    "type": "turn_end",
                    "turn_id": turn_id,
                    "awake": True,
                })
                self._emit_json_threadsafe({"type": "state", "state": "idle", "detail": "已唤醒，请说指令…"})
                return
            if decision.action == "sleep":
                self._emit_json_threadsafe({
                    "type": "transcript",
                    "turn_id": turn_id,
                    "text": raw_text,
                    "asr_ms": round(asr_ms, 1),
                })
                self._emit_json_threadsafe({
                    "type": "assistant_done",
                    "turn_id": turn_id,
                    "text": "好的，有需要再叫我。",
                })
                self._stream_cached_or_tts_ack(
                    turn_id=turn_id, voice=voice, ack_key="sleep", ack_text="好的，有需要再叫我。", cancel_ev=cancel_ev,
                )
                self._emit_json_threadsafe({"type": "turn_end", "turn_id": turn_id, "awake": False})
                self._emit_json_threadsafe({"type": "state", "state": "standby", "detail": "已休眠，请说“小爱同学”唤醒"})
                return
            if decision.triggered_wake:
                self._emit_json_threadsafe({
                    "type": "wake_ack",
                    "turn_id": turn_id,
                    "heard": raw_text,
                    "reply": "",
                    "asr_ms": round(asr_ms, 1),
                    "awake": True,
                    "inline_command": True,
                })
            user_text = decision.command
        else:
            user_text = raw_text

        self._emit_json_threadsafe({
            "type": "transcript",
            "turn_id": turn_id,
            "text": user_text,
            "raw_text": raw_text,
            "asr_ms": round(asr_ms, 1),
            "awake": self.wake_gate.is_awake(),
        })

        # Stage 3: LLM (Qwen3.6-35B-A3B) + Tool Calls + Streaming Sentence TTS
        self._emit_json_threadsafe({"type": "state", "state": "thinking", "detail": "小爱思考中…"})

        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(self.history)
        messages.append({"role": "user", "content": user_text})

        # Store turn messages cleanly so tool_calls + tool results stay in history
        # (prevents LLM from imitating plain-text confirmations without calling tools on later turns!)
        turn_start_idx = len(messages) - 1  # points to the current user message
        tool_records: list[dict[str, Any]] = []
        llm_total_ms = 0.0
        llm_ttft_ms = 0.0
        llm_tps = 0.0
        llm_cache_n = 0
        llm_prompt_n = 0
        llm_gen_tokens = 0
        tool_exec_ms = 0.0
        final_reply_text = ""
        raw_reply_text = ""

        # Tool-call loop (at most 3 rounds; usually 0 for chat, 1 for smart home)
        tts_sentences: list[str] = []
        tts_queue: queue.Queue[str | None] = queue.Queue()
        tts_metrics: dict[str, Any] = {
            "first_audio_ms": None,
            "ttfa_ms": None,
            "samples": 0,
            "chunks": 0,
            "error": None,
        }
        tts_started = threading.Event()

        def _tts_consumer() -> None:
            audio_started_sent = False
            try:
                while not cancel_ev.is_set():
                    seg = tts_queue.get()
                    if seg is None:
                        break
                    if cancel_ev.is_set():
                        break
                    tts_metrics["chunks"] += 1

                    def _on_first(ms: float) -> None:
                        nonlocal audio_started_sent
                        if tts_metrics["first_audio_ms"] is None:
                            tts_metrics["first_audio_ms"] = round(ms, 1)
                            tts_metrics["ttfa_ms"] = round((time.perf_counter() - turn_t0) * 1000.0, 1)
                        if not audio_started_sent:
                            audio_started_sent = True
                            with self._active_lock:
                                if self._active_cancel is cancel_ev:
                                    self._is_speaking = True
                            self._emit_json_threadsafe({
                                "type": "state",
                                "state": "speaking",
                                "detail": "语音播报中…",
                            })
                            self._emit_json_threadsafe({
                                "type": "audio_start",
                                "turn_id": turn_id,
                                "sample_rate": self.cfg.out_sample_rate,
                                "voice": voice,
                                "tts_first_ms": tts_metrics["first_audio_ms"],
                                "ttfa_ms": tts_metrics["ttfa_ms"],
                            })

                    for pcm_frame in self.engines.tts.synthesize_stream(
                        seg,
                        voice=voice,
                        cancel_event=cancel_ev,
                        register_abort=lambda fn: self._register_abort(cancel_ev, fn),
                        on_first_chunk=_on_first,
                    ):
                        if cancel_ev.is_set():
                            break
                        frame_samples = len(pcm_frame) // 2
                        tts_metrics["samples"] += frame_samples
                        now_m = time.monotonic()
                        frame_dur = frame_samples / float(self.cfg.out_sample_rate)
                        with self._active_lock:
                            if self._active_cancel is cancel_ev:
                                self._playback_until_mono = max(now_m, self._playback_until_mono) + frame_dur
                        self._emit_bytes_threadsafe(pcm_frame)
            except Exception as exc:
                if not cancel_ev.is_set():
                    tts_metrics["error"] = str(exc)
                    logger.exception("TTS consumer error on turn %d", turn_id)
            finally:
                with self._active_lock:
                    if self._active_cancel is cancel_ev:
                        self._is_speaking = False
                if audio_started_sent and not cancel_ev.is_set():
                    self._emit_json_threadsafe({
                        "type": "audio_end",
                        "turn_id": turn_id,
                        "samples": tts_metrics["samples"],
                        "duration_s": round(tts_metrics["samples"] / float(self.cfg.out_sample_rate), 2),
                    })

        tts_thread = threading.Thread(target=_tts_consumer, name=f"tts-turn-{turn_id}", daemon=True)

        for round_idx in range(3):
            if cancel_ev.is_set():
                return
            chunker = StreamingSentenceChunker(max_chars=self.cfg.tts_max_chunk_chars)
            round_text_parts: list[str] = []

            def _on_delta(piece: str) -> None:
                round_text_parts.append(piece)
                self._emit_json_threadsafe({
                    "type": "assistant_delta",
                    "turn_id": turn_id,
                    "delta": piece,
                })
                # Stream sentences to VoxCPM2 as soon as a clean clause completes!
                # When npu_serialize=True, chunks queue cleanly and play right after LLM releases NPU;
                # when npu_serialize=False, VoxCPM2 starts immediately in parallel!
                for seg in chunker.feed(piece):
                    tts_sentences.append(seg)
                    if not tts_started.is_set():
                        tts_started.set()
                        tts_thread.start()
                    tts_queue.put(seg)

            res = self.engines.llm.stream_chat(
                messages=messages,
                tools=SMART_HOME_TOOLS,
                on_delta=_on_delta,
                cancel_event=cancel_ev,
                register_abort=lambda fn: self._register_abort(cancel_ev, fn),
            )
            llm_total_ms += res.total_ms
            if llm_ttft_ms == 0.0:
                llm_ttft_ms = res.ttft_ms
            if res.tps > 0:
                llm_tps = res.tps
            if res.cache_n > 0:
                llm_cache_n = res.cache_n
            if res.prompt_n > 0:
                llm_prompt_n = res.prompt_n
            if res.tokens > 0:
                llm_gen_tokens += res.tokens

            if cancel_ev.is_set() or res.aborted:
                if tts_started.is_set():
                    tts_queue.put(None)
                return

            if res.tool_calls:
                self._emit_json_threadsafe({"type": "state", "state": "tool", "detail": "执行智能家居指令…"})
                messages.append({
                    "role": "assistant",
                    "content": res.text or "",
                    "tool_calls": res.tool_calls,
                })
                for tc in res.tool_calls:
                    fn_name = tc["function"]["name"]
                    raw_args = tc["function"]["arguments"]
                    try:
                        parsed_args = json.loads(raw_args) if raw_args else {}
                    except json.JSONDecodeError:
                        parsed_args = {}
                    t_tool = time.perf_counter()
                    tool_result, changed = self.home.execute_tool(fn_name, parsed_args)
                    tool_exec_ms += (time.perf_counter() - t_tool) * 1000.0
                    rec = {
                        "name": fn_name,
                        "args": parsed_args,
                        "result": tool_result,
                        "changed": changed,
                    }
                    tool_records.append(rec)
                    self._emit_json_threadsafe({
                        "type": "tool_call",
                        "turn_id": turn_id,
                        **rec,
                    })
                    self._emit_json_threadsafe({
                        "type": "home_state",
                        "home": self.home.snapshot(),
                        "changed": changed,
                    })
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    })
                # Continue next round so LLM generates natural spoken confirmation
                self._emit_json_threadsafe({"type": "state", "state": "thinking", "detail": "组织语音回复…"})
                continue

            # Final spoken reply round
            for seg in chunker.flush():
                tts_sentences.append(seg)
                if not tts_started.is_set():
                    tts_started.set()
                    tts_thread.start()
                tts_queue.put(seg)
            raw_reply_text = res.text.strip()
            final_reply_text = sanitize_for_speech(res.text) or raw_reply_text
            break

        if not final_reply_text and tool_records:
            final_reply_text = "好的，已经帮您处理好了。"
            raw_reply_text = final_reply_text
            if not tts_started.is_set():
                tts_started.set()
                tts_thread.start()
            tts_queue.put(final_reply_text)

        self._emit_json_threadsafe({
            "type": "assistant_done",
            "turn_id": turn_id,
            "text": final_reply_text,
            "tool_calls": tool_records,
        })

        # Update rolling chat history including any tool_calls + tool results from this turn.
        # Use epoch trimming (drop oldest half only when exceeding high-water mark) so normal
        # turns preserve an exact KV prefix and hit Qwen3.6's LCP prompt cache (~10x faster!).
        if final_reply_text and not cancel_ev.is_set():
            # Preserve exact raw LLM assistant text in history so Qwen3.6's KV slot matches
            # token-for-token on the next turn (avoiding checkpoint rollbacks from speech sanitization).
            messages.append({"role": "assistant", "content": raw_reply_text or final_reply_text})
            self.history.extend(messages[turn_start_idx:])
            high_water = max(64, self.cfg.max_history_turns * 4)
            hist_chars = sum(len(str(m.get("content") or "")) for m in self.history)
            if len(self.history) > high_water or hist_chars > self.cfg.max_history_chars:
                cut = len(self.history) // 2
                while cut < len(self.history) and self.history[cut].get("role") != "user":
                    cut += 1
                self.history = self.history[cut:]

        if tts_started.is_set():
            tts_queue.put(None)
            tts_thread.join(timeout=300.0)

        if cancel_ev.is_set():
            return

        if tts_metrics["error"]:
            self._emit_json_threadsafe({
                "type": "error",
                "turn_id": turn_id,
                "message": f"语音合成异常：{tts_metrics['error']}",
            })

        total_ms = (time.perf_counter() - turn_t0) * 1000.0
        # Keep wake window refreshed after AI finishes answering so follow-ups feel natural
        if self.wake_gate.wake_mode and self.wake_gate.is_awake():
            self.wake_gate.keep_awake()

        self._emit_json_threadsafe({
            "type": "turn_metrics",
            "turn_id": turn_id,
            "asr_ms": round(asr_ms, 1),
            "llm_ttft_ms": round(llm_ttft_ms, 1),
            "llm_ms": round(llm_total_ms, 1),
            "llm_tps": round(llm_tps, 1),
            "llm_cache_n": llm_cache_n,
            "llm_prompt_n": llm_prompt_n,
            "llm_tokens": llm_gen_tokens,
            "llm_ctx_tokens": llm_cache_n + llm_prompt_n + llm_gen_tokens,
            "reply_chars": len(final_reply_text),
            "history_msgs": len(self.history),
            "tool_ms": round(tool_exec_ms, 1),
            "tool_count": len(tool_records),
            "tts_chunks": tts_metrics["chunks"],
            "tts_first_ms": tts_metrics["first_audio_ms"],
            "ttfa_ms": tts_metrics["ttfa_ms"],
            "audio_s": round(tts_metrics["samples"] / float(self.cfg.out_sample_rate), 2),
            "total_ms": round(total_ms, 1),
            "voice": voice,
        })
        self._emit_json_threadsafe({
            "type": "turn_end",
            "turn_id": turn_id,
            "awake": self.wake_gate.is_awake(),
        })
        idle_detail = "已唤醒，请继续说话…" if (self.wake_gate.wake_mode and self.wake_gate.is_awake()) else "就绪，请开始说话"
        self._emit_json_threadsafe({"type": "state", "state": "idle", "detail": idle_detail})
