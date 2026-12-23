from __future__ import annotations

import re
import time
from dataclasses import dataclass


# Common ASR transcriptions / phonetic variants for "小爱同学" / "小爱"
_WAKE_PATTERNS = [
    r"(?:你好|嗨|嘿|喂|hey)?\s*[小晓肖笑][爱艾哀矮]\s*[同童通铜][学雪鞋穴]",
    r"(?:你好|嗨|嘿)\s*[小晓肖笑][爱艾]",
    r"[小晓肖笑][爱艾]\s*管家",
    r"^[小晓肖笑][爱艾](?:[，,。.！!？?\s]|$)",
]
_WAKE_REGEX = re.compile("|".join(f"(?:{p})" for p in _WAKE_PATTERNS), re.IGNORECASE)

_SLEEP_PATTERNS = [
    r"^(?:好了|好的|行了|那就这样|那你|你可以|你)?[\s，,]*(?:先)?(?:退下吧?|推下吧?|拜拜|再见|没事了|休息吧?|休眠吧?|不用了|晚安小爱|闭嘴)[\s。！!？?~～]*$",
]
_SLEEP_REGEX = re.compile("|".join(f"(?:{p})" for p in _SLEEP_PATTERNS))

_LEADING_PUNCT = re.compile(r"^[\s，,。.！!？?、：:；;~～\-]+")
_TRAILING_PUNCT = re.compile(r"[\s，,。.！!？?、：:；;~～\-]+$")


@dataclass
class WakeDecision:
    action: str  # "ignore" | "wake_only" | "command" | "sleep"
    command: str = ""
    triggered_wake: bool = False


class WakeWordGate:
    """Dual-mode wake-word gate supporting hands-free & '小爱同学' wake mode."""

    def __init__(self, wake_mode: bool = False, window_seconds: float = 20.0) -> None:
        self.wake_mode = bool(wake_mode)
        self.window_seconds = max(3.0, float(window_seconds))
        self._awake_until: float = 0.0

    def is_awake(self, now: float | None = None) -> bool:
        if not self.wake_mode:
            return True
        t = time.monotonic() if now is None else now
        return t < self._awake_until

    def awake_remaining(self, now: float | None = None) -> float:
        if not self.wake_mode:
            return 0.0
        t = time.monotonic() if now is None else now
        return max(0.0, self._awake_until - t)

    def set_wake_mode(self, enabled: bool) -> None:
        self.wake_mode = bool(enabled)
        if not self.wake_mode:
            self._awake_until = 0.0

    def keep_awake(self, now: float | None = None) -> None:
        if self.wake_mode:
            t = time.monotonic() if now is None else now
            self._awake_until = t + self.window_seconds

    def go_standby(self) -> None:
        self._awake_until = 0.0

    def evaluate(self, transcript: str, now: float | None = None) -> WakeDecision:
        text = (transcript or "").strip()
        if not text:
            return WakeDecision(action="ignore")

        t = time.monotonic() if now is None else now

        # Check explicit wake word first
        m = _WAKE_REGEX.search(text)
        if m:
            self._awake_until = t + self.window_seconds
            # Keep everything after the wake phrase (and any meaningful prefix if wake word is at end)
            after = _LEADING_PUNCT.sub("", text[m.end():])
            before = _TRAILING_PUNCT.sub("", text[:m.start()])
            # Ignore filler prefixes like "嗯" / "哎"
            if len(before) <= 2:
                before = ""
            cmd = (f"{before} {after}".strip()) if (before and after) else (after or before)
            cmd = _LEADING_PUNCT.sub("", cmd).strip()
            if not cmd or len(cmd) <= 1 and cmd in {"啊", "呀", "呢", "嗯", "哦", "嗨"}:
                return WakeDecision(action="wake_only", triggered_wake=True)
            return WakeDecision(action="command", command=cmd, triggered_wake=True)

        # Hands-free continuous mode: everything is a command
        if not self.wake_mode:
            return WakeDecision(action="command", command=text, triggered_wake=False)

        # Wake-word mode: check if still within active follow-up window
        if t < self._awake_until:
            if _SLEEP_REGEX.match(text):
                self._awake_until = 0.0
                return WakeDecision(action="sleep", command=text)
            self._awake_until = t + self.window_seconds
            return WakeDecision(action="command", command=text, triggered_wake=False)

        return WakeDecision(action="ignore")
