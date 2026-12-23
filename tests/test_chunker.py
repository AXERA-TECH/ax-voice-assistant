from __future__ import annotations

from app.chunker import StreamingSentenceChunker, sanitize_for_speech


def test_sanitize_strips_markdown_and_formats_units() -> None:
    raw = "<think>internal</think>**客厅空调**已设定为 `24°C`，亮度 **40%**。"
    clean = sanitize_for_speech(raw)
    assert "internal" not in clean
    assert "*" not in clean
    assert "`" not in clean
    assert "24摄氏度" in clean
    assert "百分之40" in clean
    assert sanitize_for_speech("草稿思考内容</think>\n\n天空是蓝色的。") == "天空是蓝色的。"


def test_streaming_chunker_fast_first_clause_and_flush() -> None:
    c = StreamingSentenceChunker(first_min_chars=8, min_chars=18, max_chars=60)
    emitted: list[str] = []
    text = "好的，客厅空调已设为二十四度，同时客厅主灯调到了暖光模式。祝您晚上愉快！"
    for ch in text:
        emitted.extend(c.feed(ch))
    emitted.extend(c.flush())
    assert len(emitted) >= 2
    assert emitted[0].startswith("好的，客厅空调已设为二十四度")
    assert "".join(emitted) == text


def test_long_story_multiparagraph_chunking_bounds() -> None:
    c = StreamingSentenceChunker(first_min_chars=18, min_chars=36, max_chars=75)
    story = (
        "从前有一只叫阿橘的小猫，最喜欢在夜晚趴在阳台上仰望璀璨的星空。\n"
        "- 第一晚，它用旧纸箱和手电筒搭了一艘闪闪发光的小飞船。\n"
        "- 第二晚，它带上小鱼干出发，穿过棉花糖一样的云层，飞向弯弯的月亮。\n"
        "在月亮上，它遇见了正在捣药的小玉兔，两只小动物一起分享零食、讲了整整一晚上的趣事。"
        "天快亮的时候，阿橘乘着温柔的星风轻轻落回窗台，盖好小毯子安心进入了甜甜的梦乡。"
    )
    emitted: list[str] = []
    for i in range(0, len(story), 5):
        emitted.extend(c.feed(story[i : i + 5]))
    emitted.extend(c.flush())
    assert len(emitted) >= 4
    assert all(len(seg) <= 75 for seg in emitted)
    assert all("-" not in seg for seg in emitted)
    assert "阿橘" in emitted[0]
    assert "梦乡" in emitted[-1]
