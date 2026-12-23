#!/usr/bin/env python3
"""100-turn daily-life & long-TTS stress test for AX Voice Assistant (256K Qwen3.6-35B-A3B on AX8860P).

Runs 100 consecutive daily-life turns inside ONE continuous session over wss://<board>:8099/ws/voice:
  - Full 256K context KV-cache accumulation across all 100 turns (zero history eviction)
  - 11 long-form TTS output turns (200-600+ chars, 25-90s continuous 48 kHz PCM streaming each)
  - 10 distributed real-audio voice turns (16kHz PCM16 -> Silero VAD v6.3 -> Qwen3-ASR -> LLM -> VoxCPM2)
  - 30+ smart-home Function Calling turns (devices, multi-device parallel, scenes, reminders, status)
  - 3 long-range memory recall checkpoints (spanning turns 2 -> 38 -> 68 -> 96)
  - Female & Male VoxCPM2 voice switching across chapters
  - Post-100 Long-TTS mid-speech barge-in verification
  - Periodic AX8860P CMM / OS RAM / NPU temperature telemetry for leak & thermal stability verification
"""
from __future__ import annotations

import asyncio
import json
import ssl
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests
import websockets

BOARD_IP = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
HTTPS_BASE = f"https://{BOARD_IP}:8099"
WSS_URL = f"wss://{BOARD_IP}:8099/ws/voice"
TTS_URL = f"http://{BOARD_IP}:18083/v1/audio/speech"

SESSION = requests.Session()
SESSION.trust_env = False


# Each tuple: (chapter, mode, kind, voice, prompt, checks)
# mode: "audio" (real PCM16 -> Silero VAD -> Qwen3-ASR) | "text" (WS text -> LLM -> VoxCPM2 48kHz PCM)
# kind: "tool" | "chat" | "long_tts" | "recall"
SCENARIO_100: list[tuple[str, str, str, str, str, dict[str, Any]]] = [
    # ===== Chapter 1 (1-10): 清晨起床与居家唤醒 =====
    ("01_清晨起床", "audio", "tool", "female", "早上好，把客厅窗帘全打开，再把客厅主灯打开。", {"expect_tool": True}),
    ("01_清晨起床", "text", "chat", "female", "我叫陈明，今天是我妈妈六十岁生日，晚上七点我们全家人打算在家吃寿喜锅和麻辣火锅，帮我记住这件事。", {}),
    ("01_清晨起床", "text", "tool", "female", "帮我看看现在家里室内温度和湿度怎么样？", {"expect_tool": True}),
    ("01_清晨起床", "text", "tool", "female", "把卧室空调关掉吧，早晨通通风。", {"expect_tool": True}),
    ("01_清晨起床", "text", "chat", "female", "早起空腹喝温水好还是直接喝黑咖啡好？", {}),
    ("01_清晨起床", "text", "tool", "female", "帮我加个提醒，今天上午十一点去蛋糕店取妈妈的生日蛋糕。", {"expect_tool": True}),
    ("01_清晨起床", "text", "tool", "female", "再加个提醒，下午四点半开始准备火锅食材。", {"expect_tool": True}),
    ("01_清晨起床", "text", "chat", "female", "今天外面下雨吗？顺便查一下今天上海的实时气温。", {}),
    ("01_清晨起床", "text", "chat", "female", "明白，那你给我推荐一套居家办公穿得舒服又不失体面的穿搭吧。", {}),
    ("01_清晨起床", "text", "long_tts", "female", "请用温柔清晰的口语，带我做一套大约260字以上的晨间十分钟全身唤醒拉伸跟练指导，从颈部肩部讲到腰背和腿部，动作步骤要详细连贯。", {"min_chars": 180, "min_audio_s": 20.0}),

    # ===== Chapter 2 (11-20): 早餐与烹饪助手 =====
    ("02_早餐烹饪", "audio", "tool", "male", "把客厅空调打开，调到二十五度，顺便把加湿器也打开。", {"expect_tool": True}),
    ("02_早餐烹饪", "text", "chat", "male", "早餐想快手做个番茄鸡蛋面，怎么把番茄炒出浓郁的汤汁？", {}),
    ("02_早餐烹饪", "text", "chat", "male", "牛奶加热的时候为什么表面容易结一层奶皮，那层奶皮有营养吗？", {}),
    ("02_早餐烹饪", "text", "long_tts", "male", "晚上我还想给妈妈做一道硬菜红烧肉，请你详细口语化地教我完整做法，从选肉焯水、炒糖色、调味炖煮到收汁，写300字以上的完整步骤。", {"min_chars": 200, "min_audio_s": 24.0}),
    ("02_早餐烹饪", "text", "chat", "male", "家里高压锅和铸铁锅炖红烧肉，口感上有什么区别？", {}),
    ("02_早餐烹饪", "text", "chat", "male", "顺便记住我妈妈不吃香菜，但特别喜欢吃菌菇和鲜虾。", {}),
    ("02_早餐烹饪", "text", "tool", "male", "让扫地机器人先开始标准模式清扫客厅吧。", {"expect_tool": True}),
    ("02_早餐烹饪", "text", "chat", "male", "切洋葱总是辣眼睛，有什么靠谱又简单的小妙招？", {}),
    ("02_早餐烹饪", "text", "chat", "male", "新鲜买回来的菌菇当天晚上吃，应该怎么清洗和保存？", {}),
    ("02_早餐烹饪", "text", "tool", "male", "把加湿器的目标湿度调到百分之五十五。", {"expect_tool": True}),

    # ===== Chapter 3 (21-30): 上午居家办公与日程管理 =====
    ("03_居家办公", "audio", "tool", "female", "开启办公模式。", {"expect_tool": True}),
    ("03_居家办公", "text", "tool", "female", "把书房台灯亮度调到百分之九十五，冷白光。", {"expect_tool": True}),
    ("03_居家办公", "text", "tool", "female", "再帮我设一个提醒，下午两点和研发团队评审端侧语音方案。", {"expect_tool": True}),
    ("03_居家办公", "text", "chat", "female", "我上午写方案容易走神，番茄工作法具体应该怎么执行更有效？", {}),
    ("03_居家办公", "text", "chat", "female", "帮我起草一句简短礼貌的微信消息，通知同事下午两点的评审会改到腾讯会议线上进行。", {}),
    ("03_居家办公", "text", "long_tts", "female", "请你帮我准备一段320字以上的口播介绍词，面向来访客户介绍全离线端侧大模型语音管家的核心优势，包括隐私安全、超低延迟、无网可用和智能家居联动，语气自然有感染力。", {"min_chars": 200, "min_audio_s": 24.0}),
    ("03_居家办公", "text", "chat", "female", "久坐办公两个小时感觉肩颈发紧，坐着能做什么快速放松动作？", {}),
    ("03_居家办公", "text", "tool", "female", "查看一下我现在所有的提醒事项。", {"expect_tool": True}),
    ("03_居家办公", "text", "chat", "female", "做技术演示的时候，如果现场突然出现设备静音没声音，通常按什么顺序排查最快？", {}),
    ("03_居家办公", "text", "tool", "female", "让扫地机器人回充吧，一会我要开会怕吵。", {"expect_tool": True}),

    # ===== Chapter 4 (31-40): 午间休闲、咖啡与记忆核对 #1 =====
    ("04_午间休闲", "audio", "tool", "male", "把客厅窗帘拉上一半，中午太阳有点晒。", {"expect_tool": True}),
    ("04_午间休闲", "text", "tool", "male", "客厅空调温度调低一度到二十四度。", {"expect_tool": True}),
    ("04_午间休闲", "text", "chat", "male", "午饭吃太饱下午容易犯困，中午小睡多久最合适？", {}),
    ("04_午间休闲", "text", "long_tts", "male", "午休醒来我想自己冲一杯手冲咖啡，请你用300字以上的自然口语，从磨豆粗细、水温控制、闷蒸到分段注水，详细讲一遍新手也能成功的完整教程。", {"min_chars": 200, "min_audio_s": 24.0}),
    ("04_午间休闲", "text", "chat", "male", "浅烘咖啡豆和中深烘咖啡豆在风味上主要有什么差别？", {}),
    ("04_午间休闲", "text", "chat", "male", "下午去超市采购今晚的食材，除了牛肉卷和菌菇鲜虾，再推荐四样适合老人小孩吃的涮菜。", {}),
    ("04_午间休闲", "text", "chat", "male", "家里空调开制冷二十六度和二十四度，省电差距大吗？", {}),
    ("04_午间休闲", "text", "recall", "female", "考考你的记性：我叫什么名字？今天是谁过生日、多少岁？晚餐准备吃什么，还有忌口和喜欢的食材是什么？", {"expect_any": ["陈明", "六十", "60", "火锅", "香菜"]}),
    ("04_午间休闲", "text", "tool", "female", "把客厅主灯先关了吧，白天自然光够亮了。", {"expect_tool": True}),
    ("04_午间休闲", "text", "chat", "female", "夸得不错，记性真好！顺便给我讲个简短冷笑话提提神。", {}),

    # ===== Chapter 5 (41-50): 下午亲子辅导与科普问答 =====
    ("05_亲子科普", "audio", "tool", "female", "把书房台灯调成自然光，亮度百分之八十五。", {"expect_tool": True}),
    ("05_亲子科普", "text", "chat", "female", "我家八岁的孩子放学回来问，为什么树叶到了秋天会变黄变红？用孩子听得懂的话讲讲。", {}),
    ("05_亲子科普", "text", "chat", "female", "那为什么夏天白天长、冬天白天短呢？也通俗解释一下。", {}),
    ("05_亲子科普", "text", "chat", "female", "孩子背古诗《静夜思》的时候，问什么是床前明月光里的床，你能趣味讲一下吗？", {}),
    ("05_亲子科普", "text", "long_tts", "female", "请给八岁小朋友讲一个350字以上生动有趣的原创科普故事：一只叫阿橘的太空小猫驾驶胡萝卜号飞船去探访月球和土星环，最后平安回家吃晚饭，语气要活泼有画面感。", {"min_chars": 220, "min_audio_s": 26.0}),
    ("05_亲子科普", "text", "chat", "female", "小朋友听得很开心，再给他出两个适合小学生猜的动物谜语，别先说谜底哦。", {}),
    ("05_亲子科普", "text", "chat", "female", "他猜第一个是熊猫、第二个是兔子，你公布一下答案并鼓励他两句吧。", {}),
    ("05_亲子科普", "text", "chat", "female", "小学生每天写作业怎么安排用眼休息，能有效预防近视？", {}),
    ("05_亲子科普", "text", "chat", "female", "顺便帮我记住，这周末我们一家人打算自驾去杭州玩两天。", {}),
    ("05_亲子科普", "text", "tool", "female", "把书房台灯关掉，孩子写完作业去休息了。", {"expect_tool": True}),

    # ===== Chapter 6 (51-60): 周末出行规划与旅行攻略 =====
    ("06_周末出行", "audio", "chat", "male", "周末自驾去杭州两日游，带老人和孩子出门要重点注意哪些安全事项？", {}),
    ("06_周末出行", "text", "chat", "male", "帮我列一下带老人和八岁孩子两天一夜自驾游的必带物品，口语化说重点就行。", {}),
    ("06_周末出行", "text", "chat", "male", "长途开车坐后排的老人容易晕车，出发前和路上有什么缓解办法？", {}),
    ("06_周末出行", "text", "chat", "male", "西湖边哪些地方既风景好又不用走太多陡坡，比较适合六十岁老人慢慢逛？", {}),
    ("06_周末出行", "text", "chat", "male", "杭州有哪些口味清淡、老人小孩都会喜欢的地道杭帮菜？", {}),
    ("06_周末出行", "text", "long_tts", "male", "请你帮我详细规划一份350字以上的杭州周末两日亲子带老人自驾行程攻略，包含第一天和第二天上午、下午、晚上的路线节奏、美食建议和休息安排，口语化连贯播报。", {"min_chars": 220, "min_audio_s": 26.0}),
    ("06_周末出行", "text", "chat", "male", "这个行程节奏很舒服，大概两大一小加一位老人，两天住宿吃饭预算怎么预估比较合理？", {}),
    ("06_周末出行", "text", "tool", "male", "帮我加一个提醒，周五晚上八点检查汽车胎压和整理出行行李。", {"expect_tool": True}),
    ("06_周末出行", "text", "chat", "male", "自驾出发前，除了胎压，车子还有哪两三项最值得自己快速检查一下？", {}),
    ("06_周末出行", "text", "chat", "male", "帮我查一下明天高速路况堵不堵车？", {}),

    # ===== Chapter 7 (61-70): 傍晚归家、多设备联动与生日晚餐 =====
    ("07_傍晚归家", "audio", "tool", "female", "我买完菜回家了，开启回家模式。", {"expect_tool": True}),
    ("07_傍晚归家", "text", "tool", "female", "把客厅主灯调成暖光亮度百分之八十五，客厅空调设到二十三度，再把客厅窗帘全拉上。", {"expect_tool": True}),
    ("07_傍晚归家", "text", "chat", "female", "今晚吃寿喜锅和麻辣锅鸳鸯锅，帮我推荐一款老人爱吃的清淡解腻蘸料调法。", {}),
    ("07_傍晚归家", "text", "chat", "female", "再帮我准备三句温暖走心、不肉麻的祝妈妈六十岁大寿的敬酒祝词。", {}),
    ("07_傍晚归家", "text", "long_tts", "female", "换季了家里有老人也有小孩，请你用300字以上的亲切口语，详细讲一讲秋季家庭日常养生、防感冒、室内温湿度调节和饮食调理的实用贴士。", {"min_chars": 200, "min_audio_s": 24.0}),
    ("07_傍晚归家", "text", "tool", "female", "把客厅电视打开，音量先调到三十五，放点背景音乐氛围。", {"expect_tool": True}),
    ("07_傍晚归家", "text", "chat", "female", "吃完火锅家里味道比较重，除了开窗通风，还有什么去除火锅味的小技巧？", {}),
    ("07_傍晚归家", "text", "recall", "female", "我顺便核对一下：今天上午我让你设过几个和今天工作或生日有关的提醒？你帮我复述一下大概内容。", {"expect_any": ["蛋糕", "火锅", "评审"]}),
    ("07_傍晚归家", "text", "tool", "female", "吃完晚饭啦，让扫地机器人用强力模式清扫一下地面吧。", {"expect_tool": True}),
    ("07_傍晚归家", "text", "chat", "female", "妈妈今天特别高兴，说那道红烧肉和鸳鸯锅都很成功！", {}),

    # ===== Chapter 8 (71-80): 晚间影音娱乐与趣味科普 =====
    ("08_晚间影音", "audio", "tool", "male", "开启影院模式。", {"expect_tool": True}),
    ("08_晚间影音", "text", "tool", "male", "把电视音量稍微调低一点到四十，别太震耳朵。", {"expect_tool": True}),
    ("08_晚间影音", "text", "tool", "male", "把客厅灯亮度再调暗一点到百分之十五，保持暖光。", {"expect_tool": True}),
    ("08_晚间影音", "text", "chat", "male", "推荐两部适合全家三代人一起看的温暖喜剧或者科幻电影。", {}),
    ("08_晚间影音", "text", "chat", "male", "看电影配零食，有什么比薯片更健康又不失口感的家庭小零食？", {}),
    ("08_晚间影音", "text", "long_tts", "male", "电影里刚提到了黑洞和引力波，全家人都挺好奇的，请你用320字以上通俗生动的口语，由浅入深地给我们科普一下黑洞是怎么形成的、引力波又是什么概念。", {"min_chars": 200, "min_audio_s": 24.0}),
    ("08_晚间影音", "text", "chat", "male", "如果人真的能看到银河系中心，那里的星星密度会比太阳系周围高很多吗？", {}),
    ("08_晚间影音", "text", "chat", "male", "讲个轻松幽默的家庭日常脑筋急转弯，逗大家乐一乐。", {}),
    ("08_晚间影音", "text", "tool", "male", "电影看完了，把客厅电视关掉，客厅灯亮度恢复到百分之六十。", {"expect_tool": True}),
    ("08_晚间影音", "text", "tool", "male", "让扫地机器人回充待命吧。", {"expect_tool": True}),

    # ===== Chapter 9 (81-90): 泡茶、家居整理与正念放松 =====
    ("09_茶道放松", "audio", "tool", "female", "把卧室空调打开，调到二十六度制冷，提前预冷一下。", {"expect_tool": True}),
    ("09_茶道放松", "text", "chat", "female", "晚上九点多想喝杯热饮，喝乌龙茶会不会影响睡眠，有没有不怎么含咖啡因的替代热饮？", {}),
    ("09_茶道放松", "text", "long_tts", "female", "不过周末白天我挺爱泡茶的，请你用300字以上的优雅口语，详细介绍一下中国乌龙茶和绿茶在选水、水温、投茶量、冲泡手法和品鉴香气上的主要区别与讲究。", {"min_chars": 200, "min_audio_s": 24.0}),
    ("09_茶道放松", "text", "chat", "female", "换季整理衣柜总是越理越乱，有什么简单好坚持的收纳原则？", {}),
    ("09_茶道放松", "text", "chat", "female", "家里的加湿器水箱应该多久清洗一次，用自来水还是纯净水更好？", {}),
    ("09_茶道放松", "text", "tool", "female", "把卧室灯打开，暖光，亮度百分之三十。", {"expect_tool": True}),
    ("09_茶道放松", "text", "chat", "female", "今天忙了一整天，又工作又给妈妈办生日宴，虽然很开心但身体挺累的。", {}),
    ("09_茶道放松", "text", "long_tts", "female", "请你用轻柔舒缓的语调，给我一段300字以上的睡前正念呼吸和身体扫描放松引导词，带我慢慢把肩膀和思绪彻底放松下来。", {"min_chars": 200, "min_audio_s": 24.0}),
    ("09_茶道放松", "text", "tool", "female", "把客厅空调关掉吧，我们准备回卧室了。", {"expect_tool": True}),
    ("09_茶道放松", "text", "tool", "female", "顺便把加湿器也关掉，明天白天再开。", {"expect_tool": True}),

    # ===== Chapter 10 (91-100): 睡前准备、终极百轮记忆回溯与晚安 =====
    ("10_睡前收尾", "audio", "tool", "male", "睡前帮我查一下现在家里还有哪些设备开着？", {"expect_tool": True}),
    ("10_睡前收尾", "text", "tool", "male", "把明天上午的提醒再核对一遍，别漏了重要的事。", {"expect_tool": True}),
    ("10_睡前收尾", "text", "tool", "male", "把卧室窗帘完全拉上，再开启睡眠模式。", {"expect_tool": True}),
    ("10_睡前收尾", "text", "tool", "male", "把卧室空调调成二十六度，保持安静舒适。", {"expect_tool": True}),
    ("10_睡前收尾", "text", "long_tts", "male", "现在已经躺下啦，请用沉稳温暖的声音，给我讲一个360字以上的治愈系晚安睡前故事，讲一座海边灯塔和一只爱听海浪声的布偶小熊，结局温馨平静。", {"min_chars": 220, "min_audio_s": 26.0}),
    ("10_睡前收尾", "text", "recall", "male", "最后做一个跨整天的终极记忆测验：请问我叫什么名字？今天家里庆祝了谁的什么大事？晚餐吃了什么？以及我们一家人周末打算去哪里玩两天？", {"expect_any": ["陈明", "妈妈", "六十", "60", "火锅", "杭州"]}),
    ("10_睡前收尾", "text", "chat", "male", "太棒了，聊了一百轮你全都记得清清楚楚，而且全程离线响应也很稳。", {}),
    ("10_睡前收尾", "text", "tool", "male", "帮我设最后一个提醒，明天早上七点半起床晨练。", {"expect_tool": True}),
    ("10_睡前收尾", "text", "tool", "male", "把客厅主灯和卧室灯确认都关掉。", {"expect_tool": True}),
    ("10_睡前收尾", "text", "chat", "male", "谢谢你陪伴了充实的一整天，晚安小爱同学，明天见！", {}),
]

assert len(SCENARIO_100) == 100, f"Expected 100 turns, got {len(SCENARIO_100)}"


def synth_test_utterance_16k(text: str) -> bytes:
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
    lead = np.zeros(int(0.2 * 16000), dtype="<i2")
    tail = np.zeros(int(0.9 * 16000), dtype="<i2")
    return np.concatenate([lead, arr16, tail]).tobytes()


async def stream_pcm_chunks(ws, pcm16: bytes, chunk_ms: int = 64, realtime_factor: float = 0.08) -> None:
    step = int(16000 * chunk_ms / 1000) * 2
    delay = (chunk_ms / 1000.0) * realtime_factor
    for off in range(0, len(pcm16), step):
        await ws.send(pcm16[off : off + step])
        if delay > 0:
            await asyncio.sleep(delay)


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


async def send_config(ws, **kw) -> None:
    await ws.send(json.dumps({"type": "config", **kw}))
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        m = await asyncio.wait_for(ws.recv(), timeout=10.0)
        if isinstance(m, str):
            ev = json.loads(m)
            if ev.get("type") == "config_ack":
                return
    raise TimeoutError("config_ack timeout")


async def drain_until_interrupted(ws) -> None:
    await ws.send(json.dumps({"type": "interrupt", "reason": "stress_sync"}))
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        m = await asyncio.wait_for(ws.recv(), timeout=5.0)
        if isinstance(m, str):
            ev = json.loads(m)
            if ev.get("type") == "interrupted":
                return


async def collect_turn(ws, *, timeout_s: float = 180.0) -> tuple[list[dict[str, Any]], bytearray]:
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
            if ev.get("type") == "turn_end":
                break
    return events, pcm


def get_health() -> dict[str, Any]:
    return SESSION.get(f"{HTTPS_BASE}/health", timeout=10, verify=False).json()


async def run_stress() -> dict[str, Any]:
    t_suite_start = time.perf_counter()
    SESSION.post(f"{HTTPS_BASE}/api/home/reset", timeout=10, verify=False)
    h0 = get_health()
    n_ctx = h0.get("services", {}).get("llm", {}).get("n_ctx")
    print(
        f"=== AX Voice Assistant 100-Turn Daily-Life & Long-TTS Stress Test ===\n"
        f"Board={BOARD_IP} | ok={h0['ok']} | warmed={h0['warmed_up']} | llm_n_ctx={n_ctx} | "
        f"CMM={h0['device']['cmm_used_gb']}/{h0['device']['cmm_total_gb']} GiB | "
        f"OS_avail={h0['device']['os_avail_gb']} GiB | Temp={h0['device']['npu_temp_c']}°C",
        flush=True,
    )
    assert h0["ok"] is True, f"Board unhealthy: {h0}"
    assert n_ctx == 262144, f"Expected 256K n_ctx (262144), got {n_ctx}"

    # Pre-synthesize the 10 distributed real-audio utterances + 1 barge-in probe
    print("Pre-synthesizing 11 real Mandarin speech probes (16kHz PCM16)...", flush=True)
    audio_probes: dict[int, bytes] = {}
    for idx, (_, mode, _, _, prompt, _) in enumerate(SCENARIO_100, start=1):
        if mode == "audio":
            audio_probes[idx] = synth_test_utterance_16k(prompt)
    barge_probe = synth_test_utterance_16k("停一下，把书房台灯打开。")
    print(f"Pre-synthesized {len(audio_probes) + 1} audio probes in {time.perf_counter() - t_suite_start:.1f}s\n", flush=True)

    ssl_ctx = ssl.create_default_context()
    ssl_ctx.check_hostname = False
    ssl_ctx.verify_mode = ssl.CERT_NONE

    records: list[dict[str, Any]] = []
    telemetry_snapshots: list[dict[str, Any]] = [
        {"at_turn": 0, "device": h0["device"], "elapsed_s": 0.0}
    ]
    current_voice = "female"
    failures: list[dict[str, Any]] = []

    async with websockets.connect(
        WSS_URL,
        ssl=ssl_ctx,
        max_size=None,
        ping_interval=None,
        close_timeout=15,
    ) as ws:
        ready = json.loads(await asyncio.wait_for(ws.recv(), timeout=15.0))
        assert ready["type"] == "ready" and ready["vad_backend"] == "silero-vad", f"Unexpected ready: {ready}"
        await send_config(ws, voice="female", wake_mode=False)

        for idx, (chapter, mode, kind, voice, prompt, checks) in enumerate(SCENARIO_100, start=1):
            if voice != current_voice:
                await send_config(ws, voice=voice)
                current_voice = voice

            # Before an audio turn, clear simulated playback timer so VAD is in normal listening state
            if mode == "audio" and idx > 1:
                await drain_until_interrupted(ws)

            t0 = time.perf_counter()
            if mode == "audio":
                await stream_pcm_chunks(ws, audio_probes[idx], realtime_factor=0.06)
            else:
                await ws.send(json.dumps({"type": "text", "text": prompt, "bypass_wake": True}))

            events, pcm = await collect_turn(ws, timeout_s=180.0)
            wall_s = time.perf_counter() - t0
            aud = analyze_pcm48(pcm)

            tr = next((e for e in events if e["type"] == "transcript"), {})
            done = next((e for e in events if e["type"] == "assistant_done"), {})
            met = next((e for e in events if e["type"] == "turn_metrics"), {})
            errs = [e for e in events if e["type"] == "error"]
            tools = [e["name"] for e in events if e["type"] == "tool_call"]
            reply = (done.get("text") or "").strip()

            turn_issues: list[str] = []
            if errs:
                turn_issues.append(f"ws_errors={errs}")
            if not reply:
                turn_issues.append("empty_reply")
            if aud["dur_s"] < 0.8:
                turn_issues.append(f"too_short_audio={aud['dur_s']}s")
            if aud["rms"] < 0.005:
                turn_issues.append(f"silent_audio_rms={aud['rms']}")
            if aud["clip_pct"] > 0.5:
                turn_issues.append(f"clipping={aud['clip_pct']}%")
            if checks.get("expect_tool") and not tools:
                turn_issues.append("missing_expected_tool")
            if kind == "long_tts":
                min_c = int(checks.get("min_chars", 180))
                min_a = float(checks.get("min_audio_s", 20.0))
                if len(reply) < min_c:
                    turn_issues.append(f"long_tts_short_text={len(reply)}<{min_c}")
                if aud["dur_s"] < min_a:
                    turn_issues.append(f"long_tts_short_audio={aud['dur_s']}s<{min_a}s")
            if checks.get("expect_any"):
                hits = [kw for kw in checks["expect_any"] if kw in reply]
                if len(hits) < 2:
                    turn_issues.append(f"recall_low_hits={hits}/{checks['expect_any']}")

            rec = {
                "turn": idx,
                "chapter": chapter,
                "mode": mode,
                "kind": kind,
                "voice": voice,
                "prompt": prompt,
                "transcript": tr.get("text", prompt),
                "reply": reply,
                "reply_chars": len(reply),
                "tools": tools,
                "asr_ms": met.get("asr_ms", 0.0),
                "llm_ttft_ms": met.get("llm_ttft_ms", 0.0),
                "llm_ms": met.get("llm_ms", 0.0),
                "llm_tps": met.get("llm_tps", 0.0),
                "llm_cache_n": met.get("llm_cache_n", 0),
                "llm_prompt_n": met.get("llm_prompt_n", 0),
                "llm_tokens": met.get("llm_tokens", 0),
                "llm_ctx_tokens": met.get("llm_ctx_tokens", 0),
                "history_msgs": met.get("history_msgs", 0),
                "tts_chunks": met.get("tts_chunks", 0),
                "tts_first_ms": met.get("tts_first_ms"),
                "ttfa_ms": met.get("ttfa_ms"),
                "audio": aud,
                "wall_s": round(wall_s, 2),
                "issues": turn_issues,
            }
            records.append(rec)
            if turn_issues:
                failures.append({"turn": idx, "kind": kind, "issues": turn_issues, "reply": reply[:120]})

            tag = f"{kind.upper():8s}"
            mtag = "MIC" if mode == "audio" else "TXT"
            status = "OK" if not turn_issues else f"WARN({';'.join(turn_issues)})"
            print(
                f"[{idx:03d}/100][{mtag}][{tag}][{voice[0].upper()}] "
                f"ctx={rec['llm_ctx_tokens']:5d} cache={rec['llm_cache_n']:5d} "
                f"llm={rec['llm_ms']:6.0f}ms({rec['llm_tps']:4.1f}t/s) "
                f"tts1={rec['tts_first_ms'] or 0:5.0f}ms ttfa={rec['ttfa_ms'] or 0:6.0f}ms "
                f"len={rec['reply_chars']:3d}ch/{rec['tts_chunks']}seg/{aud['dur_s']:5.1f}s "
                f"tools={len(tools)} | {status}",
                flush=True,
            )

            if idx % 10 == 0:
                hi = get_health()
                dev = hi["device"]
                telemetry_snapshots.append({
                    "at_turn": idx,
                    "device": dev,
                    "elapsed_s": round(time.perf_counter() - t_suite_start, 1),
                    "ctx_tokens": rec["llm_ctx_tokens"],
                    "history_msgs": rec["history_msgs"],
                })
                print(
                    f"  >>> [CHECKPOINT T{idx:03d}] CMM={dev['cmm_used_gb']}/{dev['cmm_total_gb']} GiB | "
                    f"OS_avail={dev['os_avail_gb']} GiB | Temp={dev['npu_temp_c']}°C | "
                    f"ctx={rec['llm_ctx_tokens']} tok | hist={rec['history_msgs']} msgs | "
                    f"elapsed={time.perf_counter() - t_suite_start:.0f}s",
                    flush=True,
                )

        # Post-100: Dedicated Long-TTS Mid-Speech Barge-In Verification (after 100 turns in same 256K session!)
        print("\n=== Post-100 Long-TTS Mid-Speech Barge-In Test ===", flush=True)
        await drain_until_interrupted(ws)
        await ws.send(json.dumps({
            "type": "text",
            "text": "请给我讲一个四百字左右的深海潜水艇长篇奇幻探险故事，讲得详细生动一点。",
            "bypass_wake": True,
        }))
        barge_triggered = False
        barge_pcm_before = 0
        barge_events: list[dict[str, Any]] = []
        sent_barge = False
        barge_deadline = time.monotonic() + 90.0
        while time.monotonic() < barge_deadline:
            msg = await asyncio.wait_for(ws.recv(), timeout=20.0)
            if isinstance(msg, bytes):
                if not sent_barge:
                    barge_pcm_before += len(msg)
                    # Wait until at least 1.6s of long story audio has arrived, then barge in with real speech
                    if barge_pcm_before >= int(1.6 * 48000 * 2):
                        sent_barge = True
                        await stream_pcm_chunks(ws, barge_probe, realtime_factor=0.30)
            else:
                ev = json.loads(msg)
                barge_events.append(ev)
                if ev.get("type") == "interrupted" and ev.get("reason") == "barge_in":
                    barge_triggered = True
                if barge_triggered and ev.get("type") == "turn_end":
                    break
        home_after_barge = SESSION.get(f"{HTTPS_BASE}/api/home", timeout=10, verify=False).json()
        barge_lamp_on = bool(home_after_barge["devices"]["study_lamp"]["on"])
        barge_pass = bool(barge_triggered and barge_lamp_on)
        print(
            f"[BARGE-IN AFTER 100 TURNS] triggered={barge_triggered} study_lamp_on={barge_lamp_on} "
            f"audio_before_barge={barge_pcm_before / (48000*2):.2f}s -> {'PASS' if barge_pass else 'FAIL'}",
            flush=True,
        )

    h_end = get_health()
    total_elapsed_s = round(time.perf_counter() - t_suite_start, 1)

    # Aggregate statistics
    long_turns = [r for r in records if r["kind"] == "long_tts"]
    audio_turns = [r for r in records if r["mode"] == "audio"]
    chat_turns = [r for r in records if r["kind"] == "chat"]
    tool_turns = [r for r in records if r["kind"] == "tool"]
    recall_turns = [r for r in records if r["kind"] == "recall"]

    def _avg(vals: list[float]) -> float:
        return round(statistics.mean(vals), 1) if vals else 0.0

    def _p95(vals: list[float]) -> float:
        if not vals:
            return 0.0
        sv = sorted(vals)
        return round(sv[min(len(sv) - 1, int(len(sv) * 0.95))], 1)

    cmm_start = float(h0["device"]["cmm_used_gb"])
    cmm_end = float(h_end["device"]["cmm_used_gb"])
    cmm_drift = round(cmm_end - cmm_start, 2)
    temps = [s["device"]["npu_temp_c"] for s in telemetry_snapshots if s["device"].get("npu_temp_c") is not None]
    if h_end["device"].get("npu_temp_c") is not None:
        temps.append(h_end["device"]["npu_temp_c"])

    # Compute cache hit ratios (turns 2..100)
    cache_ratios = [
        r["llm_cache_n"] / max(1, r["llm_cache_n"] + r["llm_prompt_n"]) * 100.0
        for r in records[1:]
        if r["llm_cache_n"] > 0
    ]

    summary = {
        "board": BOARD_IP,
        "llm_n_ctx": n_ctx,
        "total_turns": len(records),
        "passed_turns": sum(1 for r in records if not r["issues"]),
        "failed_turns": len(failures),
        "barge_in_after_100": {
            "passed": barge_pass,
            "triggered": barge_triggered,
            "study_lamp_on": barge_lamp_on,
        },
        "total_elapsed_s": total_elapsed_s,
        "total_generated_audio_s": round(sum(r["audio"]["dur_s"] for r in records), 1),
        "total_reply_chars": sum(r["reply_chars"] for r in records),
        "max_ctx_tokens": max(r["llm_ctx_tokens"] for r in records),
        "final_history_msgs": records[-1]["history_msgs"],
        "avg_kv_cache_hit_pct": round(statistics.mean(cache_ratios), 2) if cache_ratios else 0.0,
        "avg_llm_tps": _avg([r["llm_tps"] for r in records if r["llm_tps"] > 0]),
        "chat_avg_ttfa_ms": _avg([r["ttfa_ms"] for r in chat_turns if r["ttfa_ms"]]),
        "chat_p95_ttfa_ms": _p95([r["ttfa_ms"] for r in chat_turns if r["ttfa_ms"]]),
        "tool_avg_ttfa_ms": _avg([r["ttfa_ms"] for r in tool_turns if r["ttfa_ms"]]),
        "audio_avg_asr_ms": _avg([r["asr_ms"] for r in audio_turns if r["asr_ms"] > 0]),
        "tts_first_avg_ms": _avg([r["tts_first_ms"] for r in records if r["tts_first_ms"]]),
        "tts_first_p95_ms": _p95([r["tts_first_ms"] for r in records if r["tts_first_ms"]]),
        "max_clip_pct": max(r["audio"]["clip_pct"] for r in records),
        "long_tts_stats": {
            "count": len(long_turns),
            "passed": sum(1 for r in long_turns if not r["issues"]),
            "min_chars": min(r["reply_chars"] for r in long_turns),
            "avg_chars": round(statistics.mean(r["reply_chars"] for r in long_turns), 1),
            "max_chars": max(r["reply_chars"] for r in long_turns),
            "min_audio_s": min(r["audio"]["dur_s"] for r in long_turns),
            "avg_audio_s": round(statistics.mean(r["audio"]["dur_s"] for r in long_turns), 1),
            "max_audio_s": max(r["audio"]["dur_s"] for r in long_turns),
            "avg_tts_chunks": round(statistics.mean(r["tts_chunks"] for r in long_turns), 1),
            "max_tts_chunks": max(r["tts_chunks"] for r in long_turns),
        },
        "recall_stats": {
            "count": len(recall_turns),
            "passed": sum(1 for r in recall_turns if not r["issues"]),
            "turns": [{"turn": r["turn"], "reply": r["reply"], "issues": r["issues"]} for r in recall_turns],
        },
        "hardware": {
            "cmm_start_gb": cmm_start,
            "cmm_end_gb": cmm_end,
            "cmm_drift_gb": cmm_drift,
            "cmm_total_gb": h0["device"]["cmm_total_gb"],
            "os_avail_start_gb": h0["device"]["os_avail_gb"],
            "os_avail_end_gb": h_end["device"]["os_avail_gb"],
            "temp_min_c": min(temps) if temps else None,
            "temp_max_c": max(temps) if temps else None,
            "temp_end_c": h_end["device"]["npu_temp_c"],
        },
    }

    report = {
        "summary": summary,
        "telemetry_snapshots": telemetry_snapshots,
        "failures": failures,
        "turns": records,
    }
    out_path = Path(__file__).resolve().parent.parent / "docs" / "stress_100turns_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ 100-TURN STRESS TEST SUMMARY ================", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if failures:
        print("\nFAILURES/WARNINGS:", json.dumps(failures, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved report -> {out_path}", flush=True)

    # Reset board sandbox back to clean initial state after stress test
    SESSION.post(f"{HTTPS_BASE}/api/home/reset", timeout=10, verify=False)
    return report


if __name__ == "__main__":
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    rep = asyncio.run(run_stress())
    s = rep["summary"]
    if s["failed_turns"] > 0 or not s["barge_in_after_100"]["passed"]:
        sys.exit(2)
    print("STRESS_100TURNS_ALL_PASS", flush=True)
