from __future__ import annotations

import re

# Strip Markdown / code / control noise before sending text to TTS
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
_STRAY_THINK_PREFIX = re.compile(r"^.*?</think>\s*", re.DOTALL)
_STRAY_THINK_TAG = re.compile(r"</?think>", re.IGNORECASE)
_MD_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)
_MD_INLINE = re.compile(r"[`*_~#>]+")
_MD_LIST_BULLET = re.compile(r"(?m)^\s*[-•·]\s+")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_WHITESPACE = re.compile(r"\s+")

# Strong sentence boundaries vs softer clause boundaries (for fast first chunk)
_STRONG_BREAK = re.compile(r"([。！？!?\n]+)")
_SOFT_BREAK = re.compile(r"([，,；;：:、]+)")


def sanitize_for_speech(text: str) -> str:
    """Clean LLM text into natural spoken text suitable for VoxCPM2."""
    if not text:
        return ""
    s = _THINK_BLOCK.sub("", text)
    if "</think>" in s.lower():
        after = _STRAY_THINK_PREFIX.sub("", s)
        s = after if after.strip() else _STRAY_THINK_TAG.sub("", s)
    s = _STRAY_THINK_TAG.sub("", s)
    s = _MD_CODE_FENCE.sub(" ", s)
    s = _MD_LINK.sub(r"\1", s)
    s = _MD_LIST_BULLET.sub("", s)
    s = _MD_INLINE.sub("", s)
    s = s.replace("°C", "摄氏度").replace("℃", "摄氏度")
    s = re.sub(r"(\d+)\s*%", r"百分之\1", s)
    s = _WHITESPACE.sub(" ", s).strip()
    return s


class StreamingSentenceChunker:
    """Incremental sentence/clause splitter optimized for low-TTFA streaming TTS.

    - First chunk flushes early on a comma/colon once >= `first_min_chars` (default 8)
      or on any strong punctuation once >= 4 chars, so the user hears the first word fast.
    - Subsequent chunks group slightly larger (default >= 18 chars) to keep natural prosody
      and avoid choppy micro-segments in VoxCPM2.
    """

    def __init__(
        self,
        first_min_chars: int = 18,
        min_chars: int = 42,
        max_chars: int = 78,
    ) -> None:
        self.first_min_chars = first_min_chars
        self.min_chars = min_chars
        self.max_chars = max_chars
        self._buf = ""
        self._emitted_count = 0

    @staticmethod
    def _has_speakable_chars(text: str) -> bool:
        return bool(re.search(r"[\u4e00-\u9fffA-Za-z0-9]", text))

    def feed(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        out: list[str] = []
        while True:
            chunk = self._try_pop()
            if not chunk:
                break
            cleaned = sanitize_for_speech(chunk)
            if cleaned and self._has_speakable_chars(cleaned):
                out.append(cleaned)
                self._emitted_count += 1
        return out

    def flush(self) -> list[str]:
        rem = sanitize_for_speech(self._buf)
        self._buf = ""
        if not rem or not self._has_speakable_chars(rem):
            return []
        self._emitted_count += 1
        return [rem]

    def _try_pop(self) -> str | None:
        buf = self._buf
        if not buf:
            return None
        is_first = self._emitted_count == 0
        min_len = self.first_min_chars if is_first else self.min_chars

        # 1. Strong sentence punctuation (。！？!?\n) once enough content exists
        # Avoid emitting tiny <14-char fragments to keep VoxCPM2 speaker timbre rock-solid.
        for m in _STRONG_BREAK.finditer(buf):
            if m.end() >= (14 if is_first else max(22, min_len // 2)):
                cut = m.end()
                self._buf = buf[cut:]
                return buf[:cut]

        # 2. Soft clause punctuation (，,；;：:) only once clause is substantial
        if len(buf) >= min_len:
            for m2 in _SOFT_BREAK.finditer(buf):
                if m2.end() >= min_len:
                    cut = m2.end()
                    self._buf = buf[cut:]
                    return buf[:cut]

        # 3. Hard ceiling to keep TTS chunks responsive on run-on text
        if len(buf) >= self.max_chars:
            cut = self.max_chars
            self._buf = buf[cut:]
            return buf[:cut]

        return None
