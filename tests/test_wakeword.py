from __future__ import annotations

from app.wakeword import WakeWordGate


def test_continuous_mode_passes_all_text() -> None:
    gate = WakeWordGate(wake_mode=False)
    d = gate.evaluate("打开客厅空调")
    assert d.action == "command"
    assert d.command == "打开客厅空调"
    assert d.triggered_wake is False


def test_wake_mode_standby_wake_inline_followup_and_sleep() -> None:
    gate = WakeWordGate(wake_mode=True, window_seconds=20.0)

    # Background speech ignored in standby
    assert gate.evaluate("今天中午吃什么", now=100.0).action == "ignore"
    assert gate.is_awake(now=100.0) is False

    # Pure wake phrase (including ASR homophone)
    d1 = gate.evaluate("小艾同学", now=105.0)
    assert d1.action == "wake_only"
    assert d1.triggered_wake is True
    assert gate.is_awake(now=110.0) is True

    # Follow-up within 20s window succeeds without repeating wake word
    d2 = gate.evaluate("把客厅灯调暗到30%", now=112.0)
    assert d2.action == "command"
    assert d2.command == "把客厅灯调暗到30%"

    # Explicit sleep phrase returns to standby (including polite prefixes)
    d3 = gate.evaluate("你先休息吧。", now=115.0)
    assert d3.action == "sleep"
    assert gate.is_awake(now=116.0) is False

    # Inline wake + command executes immediately in one shot
    d4 = gate.evaluate("你好小爱，帮我开启回家模式", now=120.0)
    assert d4.action == "command"
    assert d4.triggered_wake is True
    assert d4.command == "帮我开启回家模式"

    # Window expires after 20s
    assert gate.evaluate("随便聊聊", now=145.0).action == "ignore"
