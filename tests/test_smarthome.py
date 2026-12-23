from __future__ import annotations

from app.smarthome import SmartHomeState


def test_light_ac_curtain_appliance_and_scene_tools() -> None:
    home = SmartHomeState()

    res, changed = home.execute_tool("control_ac", {"device_id": "living_ac", "on": True, "temperature": 24, "mode": "cool"})
    assert res["ok"] is True
    assert changed == ["living_ac"]
    snap = home.snapshot()
    assert snap["devices"]["living_ac"]["on"] is True
    assert snap["devices"]["living_ac"]["temperature"] == 24

    res, changed = home.execute_tool("control_light", {"device_id": "客厅主灯", "brightness": 35, "color_temp": "warm"})
    assert res["ok"] is True
    assert changed == ["living_light"]
    snap = home.snapshot()
    assert snap["devices"]["living_light"]["brightness"] == 35
    assert snap["devices"]["living_light"]["color_temp"] == "warm"

    res, changed = home.execute_tool("control_curtain", {"device_id": "all", "action": "close"})
    assert res["ok"] is True
    assert set(changed) == {"living_curtain", "bedroom_curtain"}
    assert home.snapshot()["devices"]["living_curtain"]["open_pct"] == 0

    res, changed = home.execute_tool("control_appliance", {"device_id": "vacuum", "state": "cleaning", "mode": "turbo"})
    assert res["ok"] is True
    assert home.snapshot()["devices"]["vacuum"]["state"] == "cleaning"
    assert home.snapshot()["devices"]["vacuum"]["mode"] == "turbo"

    res, changed = home.execute_tool("activate_scene", {"scene": "cinema"})
    assert res["ok"] is True
    snap = home.snapshot()
    assert snap["active_scene"] == "cinema"
    assert snap["devices"]["living_tv"]["on"] is True
    assert snap["devices"]["living_curtain"]["open_pct"] == 0
    assert snap["devices"]["living_light"]["brightness"] == 15


def test_reminders_and_reset() -> None:
    home = SmartHomeState()
    res, changed = home.execute_tool("manage_reminder", {"action": "add", "time": "明天上午10点", "content": "客户演示"})
    assert res["ok"] is True
    assert changed == ["reminders"]
    assert any(r["content"] == "客户演示" for r in home.snapshot()["reminders"])

    res, _ = home.execute_tool("manage_reminder", {"action": "delete", "content": "客户演示"})
    assert res["removed"] == 1
    assert not any(r["content"] == "客户演示" for r in home.snapshot()["reminders"])

    home.execute_tool("activate_scene", {"scene": "sleep"})
    snap = home.reset()
    assert snap["active_scene"] is None
    assert snap["devices"]["living_light"]["on"] is True
