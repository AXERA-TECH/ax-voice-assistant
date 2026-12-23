from __future__ import annotations

import base64
import io
import json
import logging
import re
import threading
import time
import wave
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import requests

from .config import Settings, settings
from .smarthome import SMART_HOME_TOOLS

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "你是运行在爱芯 AX8860 端侧芯片上的全离线智能语音管家「小爱同学」。\n"
    "核心准则：\n"
    "1. 智能家居控制：当用户要求控制灯光、空调、窗帘、扫地机、加湿器、电视、场景模式、闹钟提醒或查询家中设备状态时，"
    "必须实际调用对应工具，绝不能不调用工具就口头宣称已操作；涉及多个设备时请一次性并行调用多个工具。\n"
    "2. 自适应口语回复：\n"
    "   - 家居操作确认与日常简短问答请保持亲切、自然、精炼（一般 1 到 3 句话，60 字以内），响应迅速；\n"
    "   - 当用户要求讲故事、详细菜谱、旅行攻略、长篇科普、锻炼计划、详细教程或明确要求展开多讲几句时，"
    "请充分展开，给出内容完整、结构清晰、生动流畅的多段口语化播报（支持 200 到 600 字以上的长语音输出），不要敷衍截断。\n"
    "3. 严禁输出 Markdown 符号（不要用星号、井号、反引号、项目符号列表、横线或表情符号），数字、温度和百分比尽量写成自然中文读法。\n"
    "4. 你运行在纯离线本地环境，如被问到实时联网天气、新闻或股票等外部实时信息，请诚实简短说明当前为离线模式。"
)


def _abort_response_socket(response: requests.Response | None) -> None:
    if response is None:
        return
    raw = getattr(response, "raw", None)
    try:
        fp = getattr(raw, "_fp", None)
        fp_raw = getattr(fp, "raw", None)
        sock = getattr(fp_raw, "_sock", None) or getattr(raw, "_connection", None)
        if sock is not None and hasattr(sock, "sock") and sock.sock is not None:
            sock.sock.shutdown(2)
        elif sock is not None and hasattr(sock, "shutdown"):
            sock.shutdown(2)
    except Exception:
        pass
    try:
        if raw is not None:
            raw.close()
    except Exception:
        pass
    try:
        response.close()
    except Exception:
        pass


def _make_session() -> requests.Session:
    s = requests.Session()
    # Always talk directly to local / LAN AX8860 endpoints, bypassing any HTTP_PROXY
    s.trust_env = False
    return s


class NPUGate:
    """Optional NPU serialization lock preventing 4-core NPU contention across engines."""

    def __init__(self, serialize: bool = True) -> None:
        self.serialize = bool(serialize)
        self._lock = threading.Lock()

    def acquire(self):
        return self._lock if self.serialize else nullcontext()


class Qwen3ASRClient:
    """Client for AX8860 Qwen3-ASR-1.7B OpenAI-compatible llama-server."""

    def __init__(self, cfg: Settings, npu: NPUGate) -> None:
        self.cfg = cfg
        self.npu = npu
        self._local = threading.local()

    def _session(self) -> requests.Session:
        s = getattr(self._local, "session", None)
        if s is None:
            s = _make_session()
            self._local.session = s
        return s

    def health(self) -> dict[str, Any]:
        try:
            r = self._session().get(f"{self.cfg.asr_base}/health", timeout=2.5)
            return {"ok": r.ok, "status": r.status_code, "endpoint": self.cfg.asr_base}
        except Exception as exc:
            return {"ok": False, "error": str(exc), "endpoint": self.cfg.asr_base}

    def transcribe(
        self,
        audio_f32: np.ndarray,
        sample_rate: int = 16000,
        cancel_event: threading.Event | None = None,
    ) -> tuple[str, float]:
        if cancel_event and cancel_event.is_set():
            return "", 0.0
        t0 = time.perf_counter()
        pcm16 = np.clip(np.round(np.asarray(audio_f32, dtype=np.float32) * 32767.0), -32768, 32767).astype("<i2")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm16.tobytes())
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        payload = {
            "model": self.cfg.asr_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"format": "wav", "data": b64},
                        }
                    ],
                }
            ],
            "temperature": 0,
            "max_tokens": 256,
            "stream": False,
        }
        with self.npu.acquire():
            if cancel_event and cancel_event.is_set():
                return "", 0.0
            resp = self._session().post(
                f"{self.cfg.asr_base}/v1/chat/completions",
                json=payload,
                timeout=self.cfg.http_timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        content = data["choices"][0]["message"].get("content") or ""
        _, sep, text = content.partition("<asr_text>")
        text = (text if sep else content).strip()
        text = re.sub(r"^language\s+[^<\n]+", "", text, flags=re.IGNORECASE).strip()
        return text, (time.perf_counter() - t0) * 1000.0


@dataclass
class LLMStreamResult:
    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    tokens: int = 0
    cache_n: int = 0
    prompt_n: int = 0
    prompt_ms: float = 0.0
    tps: float = 0.0
    aborted: bool = False


class Qwen36LLMClient:
    """Streaming OpenAI-compatible client for AX8860 Qwen3.6-35B-A3B with tool calling."""

    def __init__(self, cfg: Settings, npu: NPUGate) -> None:
        self.cfg = cfg
        self.npu = npu
        self._local = threading.local()
        self._n_ctx: int | None = None

    def _session(self) -> requests.Session:
        s = getattr(self._local, "session", None)
        if s is None:
            s = _make_session()
            self._local.session = s
        return s

    def health(self) -> dict[str, Any]:
        try:
            r = self._session().get(f"{self.cfg.llm_base}/health", timeout=2.5)
            info: dict[str, Any] = {"ok": r.ok, "status": r.status_code, "endpoint": self.cfg.llm_base}
            if r.ok and self._n_ctx is None:
                try:
                    pr = self._session().get(f"{self.cfg.llm_base}/props", timeout=2.0)
                    if pr.ok:
                        n_ctx = (pr.json().get("default_generation_settings") or {}).get("n_ctx")
                        if isinstance(n_ctx, int) and n_ctx > 0:
                            self._n_ctx = n_ctx
                except Exception:
                    pass
            if self._n_ctx is not None:
                info["n_ctx"] = self._n_ctx
            return info
        except Exception as exc:
            return {"ok": False, "error": str(exc), "endpoint": self.cfg.llm_base}

    def warmup(self) -> float:
        """Prime Qwen3.6-35B-A3B's prompt cache with SYSTEM_PROMPT + SMART_HOME_TOOLS."""
        t0 = time.perf_counter()
        res = self.stream_chat(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "你好"},
            ],
            tools=SMART_HOME_TOOLS,
            max_tokens=8,
            temperature=0.0,
        )
        return (time.perf_counter() - t0) * 1000.0 if not res.aborted else 0.0

    def stream_chat(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        on_delta: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
        register_abort: Callable[[Callable[[], None]], None] | None = None,
    ) -> LLMStreamResult:
        res = LLMStreamResult()
        if cancel_event and cancel_event.is_set():
            res.aborted = True
            return res

        payload: dict[str, Any] = {
            "model": self.cfg.llm_model,
            "messages": messages,
            "temperature": self.cfg.llm_temperature if temperature is None else temperature,
            "presence_penalty": 0.0,
            "max_tokens": self.cfg.llm_max_tokens if max_tokens is None else max_tokens,
            "stream": True,
        }
        if tools:
            payload["tools"] = tools

        t0 = time.perf_counter()
        response: requests.Response | None = None
        tc_acc: dict[int, dict[str, Any]] = {}
        chunks_text: list[str] = []

        with self.npu.acquire():
            if cancel_event and cancel_event.is_set():
                res.aborted = True
                return res
            try:
                response = self._session().post(
                    f"{self.cfg.llm_base}/v1/chat/completions",
                    json=payload,
                    stream=True,
                    timeout=(min(15.0, self.cfg.http_timeout), self.cfg.http_timeout),
                )
                if register_abort is not None:
                    resp_ref = response
                    register_abort(lambda: _abort_response_socket(resp_ref))
                response.raise_for_status()
                response.encoding = "utf-8"

                for raw_bytes in response.iter_lines(decode_unicode=False):
                    if cancel_event and cancel_event.is_set():
                        res.aborted = True
                        break
                    if not raw_bytes:
                        continue
                    raw_line = raw_bytes.decode("utf-8", errors="replace")
                    if not raw_line.startswith("data:"):
                        continue
                    body = raw_line[5:].strip()
                    if body == "[DONE]":
                        break
                    try:
                        obj = json.loads(body)
                    except json.JSONDecodeError:
                        continue

                    if "timings" in obj and isinstance(obj["timings"], dict):
                        tm = obj["timings"]
                        res.cache_n = int(tm.get("cache_n") or res.cache_n)
                        res.prompt_n = int(tm.get("prompt_n") or res.prompt_n)
                        res.prompt_ms = float(tm.get("prompt_ms") or res.prompt_ms)
                        res.tokens = int(tm.get("predicted_n") or res.tokens)
                        res.tps = float(tm.get("predicted_per_second") or res.tps)

                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}

                    piece = delta.get("content")
                    if piece:
                        if res.ttft_ms == 0.0:
                            res.ttft_ms = (time.perf_counter() - t0) * 1000.0
                        chunks_text.append(piece)
                        if on_delta is not None:
                            on_delta(piece)

                    for tc in delta.get("tool_calls") or []:
                        if res.ttft_ms == 0.0:
                            res.ttft_ms = (time.perf_counter() - t0) * 1000.0
                        idx = int(tc.get("index", 0))
                        entry = tc_acc.setdefault(idx, {
                            "id": f"call_{idx}",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        })
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]
            except Exception:
                if cancel_event and cancel_event.is_set():
                    res.aborted = True
                else:
                    raise
            finally:
                _abort_response_socket(response)

        res.total_ms = (time.perf_counter() - t0) * 1000.0
        res.text = "".join(chunks_text)
        res.tool_calls = [tc_acc[i] for i in sorted(tc_acc)]
        if res.ttft_ms == 0.0:
            res.ttft_ms = res.total_ms
        return res


class VoxCPM2Client:
    """Streaming 48 kHz int16 PCM client for AX8860 VoxCPM2 with female/male voices."""

    def __init__(self, cfg: Settings, npu: NPUGate) -> None:
        self.cfg = cfg
        self.npu = npu
        self._local = threading.local()
        self._voices_meta: dict[str, dict[str, Any]] = {}
        self._voice_payloads: dict[str, dict[str, str]] = {}
        self._ack_pcm_cache: dict[tuple[str, str], bytes] = {}
        self._lock = threading.Lock()
        self._load_voices()

    def _session(self) -> requests.Session:
        s = getattr(self._local, "session", None)
        if s is None:
            s = _make_session()
            self._local.session = s
        return s

    def _load_voices(self) -> None:
        vdir = self.cfg.voices_dir
        manifest_path = vdir / "voices.json"
        if not manifest_path.is_file():
            logger.warning("voices.json not found at %s; using preset fallback", manifest_path)
            self._voices_meta = {
                "female": {"id": "female", "label": "女声 · 默认", "caption": "VoxCPM2 默认音色"},
                "male": {"id": "male", "label": "男声 · 默认", "caption": "VoxCPM2 默认音色"},
            }
            return
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("failed reading %s: %s", manifest_path, exc)
            return
        for vid, item in data.items():
            self._voices_meta[vid] = dict(item)
            wav_name = item.get("file")
            if wav_name:
                wav_path = vdir / wav_name
                if wav_path.is_file():
                    b64 = base64.b64encode(wav_path.read_bytes()).decode("ascii")
                    extra: dict[str, str] = {"ref_audio": b64}
                    if item.get("use_ref_text") and item.get("ref_text"):
                        extra["ref_text"] = str(item["ref_text"])
                    self._voice_payloads[vid] = extra

    def list_voices(self) -> list[dict[str, Any]]:
        out = []
        for vid in ("female", "male"):
            meta = self._voices_meta.get(vid) or {"id": vid, "label": "女声" if vid == "female" else "男声"}
            out.append({
                "id": vid,
                "label": meta.get("label", vid),
                "caption": meta.get("caption", ""),
                "has_reference": vid in self._voice_payloads,
            })
        return out

    def health(self) -> dict[str, Any]:
        try:
            r = self._session().get(f"{self.cfg.tts_base}/health", timeout=2.5)
            return {"ok": r.ok, "status": r.status_code, "endpoint": self.cfg.tts_base}
        except Exception as exc:
            return {"ok": False, "error": str(exc), "endpoint": self.cfg.tts_base}

    def prewarm_acks(self) -> None:
        """Warm up VoxCPM2 and pre-cache short wake/sleep acknowledgement clips in RAM."""
        phrases = [("wake", "我在，请说。"), ("sleep", "好的，有需要再叫我。")]
        for vid in ("female", "male"):
            for key, phrase in phrases:
                try:
                    chunks = list(self.synthesize_stream(phrase, voice=vid))
                    pcm = b"".join(chunks)
                    if pcm:
                        with self._lock:
                            self._ack_pcm_cache[(vid, key)] = pcm
                except Exception as exc:
                    logger.warning("VoxCPM2 prewarm (%s/%s) failed: %s", vid, key, exc)

    def get_cached_ack(self, voice: str, key: str) -> bytes | None:
        vid = voice if voice in ("female", "male") else "female"
        with self._lock:
            return self._ack_pcm_cache.get((vid, key))

    def synthesize_stream(
        self,
        text: str,
        *,
        voice: str = "female",
        cancel_event: threading.Event | None = None,
        register_abort: Callable[[Callable[[], None]], None] | None = None,
        on_first_chunk: Callable[[float], None] | None = None,
    ) -> Iterator[bytes]:
        """Yield 200 ms aligned 48 kHz mono int16 PCM byte chunks from VoxCPM2."""
        if not text.strip() or (cancel_event and cancel_event.is_set()):
            return
        vid = voice if voice in ("female", "male") else "female"
        # Proportional step ceiling (~1.3-1.6 steps/char nominal -> 2.6x safety margin)
        # gives generous room for long expressive sentences while still guarding against
        # rare stop-token misses.
        speakable_len = max(4, len(re.sub(r"\s+", "", text)))
        max_steps = max(24, min(240, int(speakable_len * 2.6) + 20))
        payload: dict[str, Any] = {
            "model": self.cfg.tts_model,
            "input": text,
            "response_format": "pcm",
            "stream": True,
            # VoxCPM2 temperature is flow-matching initial noise variance; keep 1.0!
            "temperature": 1.0,
            "max_steps": max_steps,
            "seed": 42,
        }
        ref = self._voice_payloads.get(vid)
        if ref:
            payload.update(ref)

        target_bytes = max(2, int(self.cfg.tts_chunk_samples) * 2)
        first_reported = False
        response: requests.Response | None = None
        pending = bytearray()

        with self.npu.acquire():
            if cancel_event and cancel_event.is_set():
                return
            t0 = time.perf_counter()
            try:
                response = self._session().post(
                    f"{self.cfg.tts_base}/v1/audio/speech",
                    json=payload,
                    stream=True,
                    timeout=(min(15.0, self.cfg.http_timeout), self.cfg.http_timeout),
                )
                if register_abort is not None:
                    resp_ref = response
                    register_abort(lambda: _abort_response_socket(resp_ref))
                response.raise_for_status()

                for raw in response.iter_content(chunk_size=target_bytes):
                    if cancel_event and cancel_event.is_set():
                        break
                    if not raw:
                        continue
                    pending.extend(raw)
                    while len(pending) >= target_bytes:
                        if cancel_event and cancel_event.is_set():
                            break
                        frame = bytes(pending[:target_bytes])
                        del pending[:target_bytes]
                        if not first_reported:
                            first_reported = True
                            if on_first_chunk is not None:
                                on_first_chunk((time.perf_counter() - t0) * 1000.0)
                        yield frame

                if not (cancel_event and cancel_event.is_set()) and len(pending) >= 2:
                    even = len(pending) // 2 * 2
                    frame = bytes(pending[:even])
                    if not first_reported:
                        first_reported = True
                        if on_first_chunk is not None:
                            on_first_chunk((time.perf_counter() - t0) * 1000.0)
                    yield frame
            except Exception:
                if cancel_event and cancel_event.is_set():
                    return
                raise
            finally:
                _abort_response_socket(response)


class TempmonClient:
    """Read-only client for board tempmon :8080/api/stats."""

    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self._session = _make_session()

    def stats(self) -> dict[str, Any]:
        try:
            r = self._session.get(self.cfg.stats_url, timeout=2.0)
            r.raise_for_status()
            d = r.json()
            cmm = d.get("cmm") or {}
            mem = d.get("mem") or {}
            ddr = d.get("ddr") or {}
            zones = d.get("zones") or []
            temps = [float(z["c"]) for z in zones if isinstance(z, dict) and z.get("c") is not None]
            return {
                "available": True,
                "cmm_used_gb": round(float(cmm.get("used_kb", 0)) / 1048576.0, 2),
                "cmm_total_gb": round(float(cmm.get("total_kb", 0)) / 1048576.0, 2),
                "os_avail_gb": round(float(mem.get("avail_kb", 0)) / 1048576.0, 2),
                "os_total_gb": round(float(mem.get("total_kb", 0)) / 1048576.0, 2),
                "ddr_bw_gbps": ddr.get("used_bw_gbps"),
                "npu_temp_c": round(max(temps), 1) if temps else None,
                "load": d.get("load"),
                "chip": (d.get("agent") or {}).get("chip_type") or "AX8860P",
            }
        except Exception as exc:
            return {"available": False, "error": str(exc)}


class EngineBundle:
    """Container for all board engines + shared NPU gate."""

    def __init__(self, cfg: Settings | None = None) -> None:
        self.cfg = cfg or settings
        self.npu = NPUGate(serialize=self.cfg.npu_serialize)
        self.asr = Qwen3ASRClient(self.cfg, self.npu)
        self.llm = Qwen36LLMClient(self.cfg, self.npu)
        self.tts = VoxCPM2Client(self.cfg, self.npu)
        self.tempmon = TempmonClient(self.cfg)
        self.warmed_up = False

    def health(self) -> dict[str, Any]:
        asr_h = self.asr.health()
        llm_h = self.llm.health()
        tts_h = self.tts.health()
        return {
            "ok": bool(asr_h["ok"] and llm_h["ok"] and tts_h["ok"]),
            "warmed_up": self.warmed_up,
            "services": {
                "asr": {"name": "Qwen3-ASR-1.7B", **asr_h},
                "llm": {"name": "Qwen3.6-35B-A3B", **llm_h},
                "tts": {"name": "VoxCPM2", **tts_h},
            },
            "voices": self.tts.list_voices(),
            "device": self.tempmon.stats(),
        }

    def warmup_background(self) -> None:
        def _worker() -> None:
            try:
                t0 = time.perf_counter()
                llm_ms = self.llm.warmup()
                self.tts.prewarm_acks()
                self.warmed_up = True
                logger.info(
                    "Warmup completed in %.2fs (Qwen3.6 cache primed in %.0fms + VoxCPM2 acks cached)",
                    time.perf_counter() - t0, llm_ms,
                )
            except Exception as exc:
                logger.warning("Background warmup warning: %s", exc)

        threading.Thread(target=_worker, name="ax-voice-warmup", daemon=True).start()
