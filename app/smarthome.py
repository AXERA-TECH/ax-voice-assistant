from __future__ import annotations

import copy
import datetime as dt
import json
import os
import threading
import time
from pathlib import Path
from typing import Any


INITIAL_DEVICES: dict[str, dict[str, Any]] = {
    "living_light": {
        "id": "living_light",
        "name": "客厅主灯",
        "room": "客厅",
        "kind": "light",
        "on": True,
        "brightness": 80,
        "color_temp": "neutral",  # warm | neutral | cool
    },
    "living_ac": {
        "id": "living_ac",
        "name": "客厅空调",
        "room": "客厅",
        "kind": "ac",
        "on": False,
        "temperature": 25,
        "mode": "cool",  # cool | heat | dry | fan | auto
    },
    "living_curtain": {
        "id": "living_curtain",
        "name": "客厅窗帘",
        "room": "客厅",
        "kind": "curtain",
        "open_pct": 100,
    },
    "living_tv": {
        "id": "living_tv",
        "name": "客厅电视",
        "room": "客厅",
        "kind": "tv",
        "on": False,
        "volume": 35,
        "source": "智能桌面",
    },
    "bedroom_light": {
        "id": "bedroom_light",
        "name": "卧室吸顶灯",
        "room": "卧室",
        "kind": "light",
        "on": False,
        "brightness": 50,
        "color_temp": "warm",
    },
    "bedroom_ac": {
        "id": "bedroom_ac",
        "name": "卧室空调",
        "room": "卧室",
        "kind": "ac",
        "on": False,
        "temperature": 26,
        "mode": "cool",
    },
    "bedroom_curtain": {
        "id": "bedroom_curtain",
        "name": "卧室窗帘",
        "room": "卧室",
        "kind": "curtain",
        "open_pct": 60,
    },
    "study_lamp": {
        "id": "study_lamp",
        "name": "书房台灯",
        "room": "书房",
        "kind": "light",
        "on": False,
        "brightness": 90,
        "color_temp": "cool",
    },
    "vacuum": {
        "id": "vacuum",
        "name": "扫地机器人",
        "room": "客厅",
        "kind": "vacuum",
        "state": "docked",  # docked | cleaning | paused | returning
        "mode": "standard",  # quiet | standard | turbo
        "battery": 96,
    },
    "humidifier": {
        "id": "humidifier",
        "name": "加湿器",
        "room": "客厅",
        "kind": "humidifier",
        "on": False,
        "target_humidity": 55,
        "current_humidity": 46,
    },
}

SCENES: dict[str, dict[str, Any]] = {
    "home": {
        "id": "home",
        "name": "回家模式",
        "description": "打开客厅主灯（暖光 85%）、开启客厅空调 24°C 制冷、打开窗帘 80%、打开加湿器",
        "actions": [
            ("living_light", {"on": True, "brightness": 85, "color_temp": "warm"}),
            ("living_ac", {"on": True, "temperature": 24, "mode": "cool"}),
            ("living_curtain", {"open_pct": 80}),
            ("humidifier", {"on": True, "target_humidity": 55}),
        ],
    },
    "sleep": {
        "id": "sleep",
        "name": "睡眠模式",
        "description": "关闭客厅灯/电视/书房灯、拉上全部窗帘、卧室空调 26°C 静音、卧室灯调暗暖光关闭",
        "actions": [
            ("living_light", {"on": False}),
            ("living_tv", {"on": False}),
            ("study_lamp", {"on": False}),
            ("bedroom_light", {"on": False, "brightness": 10, "color_temp": "warm"}),
            ("living_curtain", {"open_pct": 0}),
            ("bedroom_curtain", {"open_pct": 0}),
            ("living_ac", {"on": False}),
            ("bedroom_ac", {"on": True, "temperature": 26, "mode": "cool"}),
            ("vacuum", {"state": "docked"}),
        ],
    },
    "cinema": {
        "id": "cinema",
        "name": "影院模式",
        "description": "拉上客厅窗帘、客厅灯调至暖光 15%、打开客厅电视（音量 50）",
        "actions": [
            ("living_curtain", {"open_pct": 0}),
            ("living_light", {"on": True, "brightness": 15, "color_temp": "warm"}),
            ("living_tv", {"on": True, "volume": 50, "source": "影院播放"}),
        ],
    },
    "work": {
        "id": "work",
        "name": "办公模式",
        "description": "打开书房台灯（冷白光 100%）、关闭客厅电视、开启加湿器",
        "actions": [
            ("study_lamp", {"on": True, "brightness": 100, "color_temp": "cool"}),
            ("living_tv", {"on": False}),
            ("humidifier", {"on": True, "target_humidity": 50}),
        ],
    },
    "leave": {
        "id": "leave",
        "name": "离家模式",
        "description": "关闭全部灯光、空调、电视与加湿器，启动扫地机器人自动清扫",
        "actions": [
            ("living_light", {"on": False}),
            ("bedroom_light", {"on": False}),
            ("study_lamp", {"on": False}),
            ("living_ac", {"on": False}),
            ("bedroom_ac", {"on": False}),
            ("living_tv", {"on": False}),
            ("humidifier", {"on": False}),
            ("vacuum", {"state": "cleaning", "mode": "standard"}),
        ],
    },
}

ROOM_ALIASES = {
    "客厅": "living",
    "大厅": "living",
    "卧室": "bedroom",
    "主卧": "bedroom",
    "房间": "bedroom",
    "书房": "study",
    "办公": "study",
}


def _clamp(val: int | float, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(round(val))))


class SmartHomeState:
    """Thread-safe virtual Xiaomi-style Smart Home sandbox state with optional cross-process JSON sync."""

    def __init__(self, state_file: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._state_file = state_file
        self._last_mtime_ns = 0
        self._devices: dict[str, dict[str, Any]] = copy.deepcopy(INITIAL_DEVICES)
        self._active_scene: str | None = None
        self._reminders: list[dict[str, Any]] = [
            {
                "id": "rem-1",
                "time": "明天 09:30",
                "content": "产品评审会",
                "created_at": time.time(),
            }
        ]
        self._next_rem_id = 2
        self._event_log: list[dict[str, Any]] = []
        self._indoor_temp_c = 25.4
        self._indoor_humidity = 46
        if self._state_file is not None:
            self._sync_from_disk_locked()
            if not self._state_file.is_file():
                self._persist_locked()

    def _sync_from_disk_locked(self) -> None:
        if self._state_file is None or not self._state_file.is_file():
            return
        try:
            st = self._state_file.stat()
            if st.st_mtime_ns <= self._last_mtime_ns:
                return
            data = json.loads(self._state_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("devices"), dict):
                self._devices = data["devices"]
                self._active_scene = data.get("active_scene")
                self._reminders = data.get("reminders") or []
                self._next_rem_id = int(data.get("next_rem_id") or (len(self._reminders) + 2))
                self._event_log = data.get("events") or []
                self._last_mtime_ns = st.st_mtime_ns
        except Exception:
            pass

    def _persist_locked(self) -> None:
        if self._state_file is None:
            return
        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._state_file.with_suffix(".json.tmp")
            payload = {
                "devices": self._devices,
                "active_scene": self._active_scene,
                "reminders": self._reminders,
                "next_rem_id": self._next_rem_id,
                "events": self._event_log[:30],
            }
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self._state_file)
            self._last_mtime_ns = self._state_file.stat().st_mtime_ns
        except Exception:
            pass

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._devices = copy.deepcopy(INITIAL_DEVICES)
            self._active_scene = None
            self._reminders = [
                {
                    "id": "rem-1",
                    "time": "明天 09:30",
                    "content": "产品评审会",
                    "created_at": time.time(),
                }
            ]
            self._next_rem_id = 2
            self._event_log = []
            self._persist_locked()
            return self._snapshot_locked()

    def _record_event_locked(self, tool: str, summary: str, changed: list[str]) -> None:
        self._event_log.insert(0, {
            "at": dt.datetime.now().strftime("%H:%M:%S"),
            "tool": tool,
            "summary": summary,
            "changed": changed,
        })
        del self._event_log[30:]

    def _snapshot_locked(self) -> dict[str, Any]:
        return {
            "devices": copy.deepcopy(self._devices),
            "active_scene": self._active_scene,
            "scenes": [
                {"id": s["id"], "name": s["name"], "description": s["description"]}
                for s in SCENES.values()
            ],
            "reminders": copy.deepcopy(self._reminders),
            "environment": {
                "indoor_temp_c": self._indoor_temp_c,
                "indoor_humidity": self._indoor_humidity,
            },
            "events": copy.deepcopy(self._event_log[:12]),
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._sync_from_disk_locked()
            return self._snapshot_locked()

    def _resolve_device_id(self, raw_id: str | None, kind: str | None = None) -> str | None:
        if not raw_id:
            if kind == "vacuum":
                return "vacuum"
            if kind == "humidifier":
                return "humidifier"
            if kind == "tv":
                return "living_tv"
            return None
        key = str(raw_id).strip().lower()
        if key in self._devices:
            return key
        # Match by Chinese name or room + kind
        for dev_id, dev in self._devices.items():
            if dev["name"] == raw_id or dev["name"] in str(raw_id):
                return dev_id
        for alias, prefix in ROOM_ALIASES.items():
            if alias in str(raw_id):
                if kind == "light":
                    return "study_lamp" if prefix == "study" else f"{prefix}_light"
                if kind == "ac":
                    return f"{prefix}_ac" if f"{prefix}_ac" in self._devices else "living_ac"
                if kind == "curtain":
                    return f"{prefix}_curtain" if f"{prefix}_curtain" in self._devices else "living_curtain"
        # Single-room fallback
        if kind == "light":
            return "living_light"
        if kind == "ac":
            return "living_ac"
        if kind == "curtain":
            return "living_curtain"
        if kind == "tv":
            return "living_tv"
        if kind == "vacuum":
            return "vacuum"
        if kind == "humidifier":
            return "humidifier"
        return None

    def apply_direct_patch(self, device_id: str, patch: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        """Direct UI click control for a single device."""
        with self._lock:
            self._sync_from_disk_locked()
            if device_id not in self._devices:
                return False, {"error": f"unknown device: {device_id}"}
            dev = self._devices[device_id]
            for k, v in patch.items():
                if k == "on":
                    dev["on"] = bool(v)
                elif k == "brightness":
                    dev["brightness"] = _clamp(v, 0, 100)
                    if dev["brightness"] > 0:
                        dev["on"] = True
                elif k == "color_temp" and v in {"warm", "neutral", "cool"}:
                    dev["color_temp"] = v
                elif k == "temperature":
                    dev["temperature"] = _clamp(v, 16, 30)
                elif k == "mode":
                    if dev["kind"] == "ac" and v in {"cool", "heat", "dry", "fan", "auto"}:
                        dev["mode"] = v
                    elif dev["kind"] == "vacuum" and v in {"quiet", "standard", "turbo"}:
                        dev["mode"] = v
                elif k == "open_pct":
                    dev["open_pct"] = _clamp(v, 0, 100)
                elif k == "volume":
                    dev["volume"] = _clamp(v, 0, 100)
                elif k == "state" and dev["kind"] == "vacuum" and v in {"docked", "cleaning", "paused", "returning"}:
                    dev["state"] = v
                elif k == "target_humidity":
                    dev["target_humidity"] = _clamp(v, 30, 75)
            self._active_scene = None
            self._record_event_locked("ui_control", f"手动调整 {dev['name']}", [device_id])
            self._persist_locked()
            return True, self._snapshot_locked()

    def execute_tool(self, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Execute an LLM tool call; returns (result_payload, changed_device_ids)."""
        args = args if isinstance(args, dict) else {}
        with self._lock:
            self._sync_from_disk_locked()
            res, changed = self._execute_tool_locked(name, args)
            if changed:
                self._persist_locked()
            return res, changed

    def _execute_tool_locked(self, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        if True:
            if name == "control_light":
                room_or_id = args.get("device_id") or args.get("room") or "living_light"
                if str(room_or_id).lower() in {"all", "全部", "所有", "全屋"}:
                    targets = ["living_light", "bedroom_light", "study_lamp"]
                else:
                    dev_id = self._resolve_device_id(room_or_id, kind="light")
                    targets = [dev_id] if dev_id else ["living_light"]
                updated_names = []
                for dev_id in targets:
                    dev = self._devices[dev_id]
                    if "on" in args and args["on"] is not None:
                        dev["on"] = bool(args["on"])
                    if "brightness" in args and args["brightness"] is not None:
                        dev["brightness"] = _clamp(args["brightness"], 0, 100)
                        if "on" not in args:
                            dev["on"] = dev["brightness"] > 0
                    if "color_temp" in args and args["color_temp"] in {"warm", "neutral", "cool"}:
                        dev["color_temp"] = args["color_temp"]
                        if "on" not in args:
                            dev["on"] = True
                    updated_names.append(dev["name"])
                self._active_scene = None
                summary = f"灯光控制：{', '.join(updated_names)}"
                self._record_event_locked(name, summary, targets)
                return {
                    "ok": True,
                    "updated": [self._devices[t] for t in targets],
                }, targets

            if name == "control_ac":
                room_or_id = args.get("device_id") or args.get("room") or "living_ac"
                if str(room_or_id).lower() in {"all", "全部", "所有", "全屋"}:
                    targets = ["living_ac", "bedroom_ac"]
                else:
                    dev_id = self._resolve_device_id(room_or_id, kind="ac")
                    targets = [dev_id] if dev_id else ["living_ac"]
                for dev_id in targets:
                    dev = self._devices[dev_id]
                    if "on" in args and args["on"] is not None:
                        dev["on"] = bool(args["on"])
                    if "temperature" in args and args["temperature"] is not None:
                        dev["temperature"] = _clamp(args["temperature"], 16, 30)
                        if "on" not in args:
                            dev["on"] = True
                    if "mode" in args and args["mode"] in {"cool", "heat", "dry", "fan", "auto"}:
                        dev["mode"] = args["mode"]
                        if "on" not in args:
                            dev["on"] = True
                self._active_scene = None
                summary = f"空调控制：{', '.join(self._devices[t]['name'] for t in targets)}"
                self._record_event_locked(name, summary, targets)
                return {
                    "ok": True,
                    "updated": [self._devices[t] for t in targets],
                }, targets

            if name == "control_curtain":
                room_or_id = args.get("device_id") or args.get("room") or "living_curtain"
                if str(room_or_id).lower() in {"all", "全部", "所有", "全屋"}:
                    targets = ["living_curtain", "bedroom_curtain"]
                else:
                    dev_id = self._resolve_device_id(room_or_id, kind="curtain")
                    targets = [dev_id] if dev_id else ["living_curtain"]
                pct = args.get("open_pct")
                action = str(args.get("action") or "").lower()
                if pct is None:
                    if action in {"open", "打开", "拉开"}:
                        pct = 100
                    elif action in {"close", "关闭", "拉上"}:
                        pct = 0
                    elif action in {"half", "一半", "半开"}:
                        pct = 50
                    else:
                        pct = 100
                clamped = _clamp(pct, 0, 100)
                for dev_id in targets:
                    self._devices[dev_id]["open_pct"] = clamped
                self._active_scene = None
                summary = f"窗帘控制：{', '.join(self._devices[t]['name'] for t in targets)} → {clamped}%"
                self._record_event_locked(name, summary, targets)
                return {
                    "ok": True,
                    "updated": [self._devices[t] for t in targets],
                }, targets

            if name == "control_appliance":
                dev_id = self._resolve_device_id(args.get("device_id") or args.get("appliance"))
                if not dev_id or dev_id not in self._devices:
                    return {"ok": False, "error": "未找到该家电设备"}, []
                dev = self._devices[dev_id]
                if dev["kind"] == "vacuum":
                    state = str(args.get("state") or "").lower()
                    if state in {"start", "clean", "cleaning", "开始", "清扫"} or args.get("on") is True:
                        dev["state"] = "cleaning"
                    elif state in {"pause", "paused", "暂停"}:
                        dev["state"] = "paused"
                    elif state in {"stop", "return", "returning", "dock", "docked", "回充", "停止"} or args.get("on") is False:
                        dev["state"] = "returning"
                    if args.get("mode") in {"quiet", "standard", "turbo"}:
                        dev["mode"] = args["mode"]
                elif dev["kind"] == "humidifier":
                    if "on" in args and args["on"] is not None:
                        dev["on"] = bool(args["on"])
                    if "target_humidity" in args and args["target_humidity"] is not None:
                        dev["target_humidity"] = _clamp(args["target_humidity"], 30, 75)
                        if "on" not in args:
                            dev["on"] = True
                elif dev["kind"] == "tv":
                    if "on" in args and args["on"] is not None:
                        dev["on"] = bool(args["on"])
                    if "volume" in args and args["volume"] is not None:
                        dev["volume"] = _clamp(args["volume"], 0, 100)
                        if "on" not in args:
                            dev["on"] = True
                self._active_scene = None
                self._record_event_locked(name, f"家电控制：{dev['name']}", [dev_id])
                return {"ok": True, "updated": dev}, [dev_id]

            if name == "activate_scene":
                raw_scene = str(args.get("scene") or "").strip().lower()
                scene_map = {
                    "home": "home", "回家": "home", "回家模式": "home",
                    "sleep": "sleep", "睡眠": "sleep", "睡眠模式": "sleep", "晚安": "sleep",
                    "cinema": "cinema", "影院": "cinema", "观影": "cinema", "影院模式": "cinema",
                    "work": "work", "办公": "work", "工作": "work", "办公模式": "work",
                    "leave": "leave", "离家": "leave", "出门": "leave", "离家模式": "leave",
                }
                scene_id = scene_map.get(raw_scene)
                if not scene_id:
                    for k, v in scene_map.items():
                        if k in raw_scene:
                            scene_id = v
                            break
                if not scene_id or scene_id not in SCENES:
                    return {"ok": False, "error": f"不支持的场景: {raw_scene}"}, []
                scene = SCENES[scene_id]
                changed = []
                for dev_id, patch in scene["actions"]:
                    self._devices[dev_id].update(patch)
                    changed.append(dev_id)
                self._active_scene = scene_id
                self._record_event_locked(name, f"激活场景：{scene['name']}", changed)
                return {
                    "ok": True,
                    "scene": scene["name"],
                    "description": scene["description"],
                    "changed_count": len(changed),
                }, changed

            if name == "manage_reminder":
                action = str(args.get("action") or "add").lower()
                if action in {"list", "query", "查看"}:
                    return {"ok": True, "reminders": copy.deepcopy(self._reminders)}, []
                if action in {"clear", "delete", "cancel", "删除", "取消"}:
                    keyword = str(args.get("content") or args.get("id") or "").strip()
                    before = len(self._reminders)
                    if keyword:
                        self._reminders = [
                            r for r in self._reminders
                            if keyword not in r["content"] and keyword != r["id"]
                        ]
                    else:
                        self._reminders = []
                    removed = before - len(self._reminders)
                    self._record_event_locked(name, f"取消提醒（{removed} 条）", ["reminders"])
                    return {"ok": True, "removed": removed, "reminders": copy.deepcopy(self._reminders)}, ["reminders"]
                rem_time = str(args.get("time") or "稍后").strip()
                content = str(args.get("content") or "日程提醒").strip()
                item = {
                    "id": f"rem-{self._next_rem_id}",
                    "time": rem_time,
                    "content": content,
                    "created_at": time.time(),
                }
                self._next_rem_id += 1
                self._reminders.insert(0, item)
                self._record_event_locked(name, f"新建提醒：{rem_time} {content}", ["reminders"])
                return {"ok": True, "created": item, "total": len(self._reminders)}, ["reminders"]

            if name == "get_home_status":
                return {
                    "ok": True,
                    "current_time": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "environment": {
                        "indoor_temp_c": self._indoor_temp_c,
                        "indoor_humidity": self._indoor_humidity,
                    },
                    "active_scene": self._active_scene,
                    "devices": copy.deepcopy(self._devices),
                    "reminders": copy.deepcopy(self._reminders),
                }, []

            return {"ok": False, "error": f"unknown tool: {name}"}, []


SMART_HOME_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "control_light",
            "description": "控制家中灯光开关、亮度（0-100）和色温（warm 暖光 / neutral 中性光 / cool 冷白光）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "device_id": {
                        "type": "string",
                        "description": "设备 ID 或房间名：living_light（客厅主灯）、bedroom_light（卧室吸顶灯）、study_lamp（书房台灯）或 all（全屋灯光）",
                    },
                    "on": {"type": "boolean", "description": "是否开灯"},
                    "brightness": {"type": "integer", "description": "亮度 0-100"},
                    "color_temp": {"type": "string", "enum": ["warm", "neutral", "cool"]},
                },
                "required": ["device_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "control_ac",
            "description": "控制客厅或卧室空调的开关、目标温度（16-30°C）和模式（cool 制冷 / heat 制热 / dry 除湿 / fan 送风 / auto 自动）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "device_id": {
                        "type": "string",
                        "description": "设备 ID 或房间名：living_ac（客厅空调）、bedroom_ac（卧室空调）或 all",
                    },
                    "on": {"type": "boolean"},
                    "temperature": {"type": "integer", "description": "目标温度 16-30"},
                    "mode": {"type": "string", "enum": ["cool", "heat", "dry", "fan", "auto"]},
                },
                "required": ["device_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "control_curtain",
            "description": "控制客厅或卧室窗帘的开合百分比（0 全关，100 全开）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "device_id": {
                        "type": "string",
                        "description": "living_curtain（客厅窗帘）、bedroom_curtain（卧室窗帘）或 all",
                    },
                    "open_pct": {"type": "integer", "description": "开合比例 0-100"},
                    "action": {"type": "string", "enum": ["open", "close", "half"]},
                },
                "required": ["device_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "control_appliance",
            "description": "控制扫地机器人（vacuum）、加湿器（humidifier）或客厅电视（living_tv）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "device_id": {
                        "type": "string",
                        "enum": ["vacuum", "humidifier", "living_tv"],
                    },
                    "on": {"type": "boolean"},
                    "state": {"type": "string", "enum": ["cleaning", "paused", "returning", "docked"]},
                    "mode": {"type": "string", "enum": ["quiet", "standard", "turbo"]},
                    "target_humidity": {"type": "integer", "description": "加湿器目标湿度 30-75"},
                    "volume": {"type": "integer", "description": "电视音量 0-100"},
                },
                "required": ["device_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "activate_scene",
            "description": "一键激活全屋智能场景：home（回家模式）、sleep（睡眠模式）、cinema（影院模式）、work（办公模式）、leave（离家模式）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "scene": {"type": "string", "enum": ["home", "sleep", "cinema", "work", "leave"]},
                },
                "required": ["scene"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "manage_reminder",
            "description": "添加、查看或删除闹钟与日程提醒。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["add", "list", "delete"]},
                    "time": {"type": "string", "description": "提醒时间，例如 明天早上8点、半小时后"},
                    "content": {"type": "string", "description": "提醒事项内容"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_home_status",
            "description": "查询当前时间、室内温湿度、全屋所有智能设备状态以及提醒列表。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]
