# AX Voice Assistant · AX 智能语音助手

[![CI](https://github.com/AXERA-TECH/ax-voice-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/AXERA-TECH/ax-voice-assistant/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/AXERA-TECH/ax-voice-assistant)](https://github.com/AXERA-TECH/ax-voice-assistant/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)

**Fully offline, real-time end-to-end voice assistant & smart-home agent running 100% on a single AX8860P edge NPU.**

运行在 **AX8860P** 端侧芯片上的全离线端到端实时语音智能助手示例，集成 **Silero VAD v6.3 + Qwen3-ASR-1.7B + Qwen3.6-35B-A3B (NVFP4, 256K 上下文) + VoxCPM2 (48 kHz 流式双音色 TTS)** 全链路本地推理，支持浏览器麦克风实时全双工对话、长语音流式播报、随时语音打断与智能家居沙盘联动，不依赖任何云端 API。

![AX Voice Assistant Demo](docs/media/demo.gif)

---

## 核心特性

- **100% 离线端到端运行于单颗 AX8860P（256K 超长上下文）**：ASR、35B MoE LLM（`-c 262144` 完整 256K 上下文）、48 kHz 神经 TTS 三套 NPU 服务同机常驻，实测总 CMM 仅占 **32.01 / 48.00 GiB**（仍余 **15.99 GiB**），OS 可用内存仍余 **8+ GiB**，100 轮压测 T50→T100 显存漂移 **0.00 GiB**。
- **Qwen3.6-35B-A3B 原生 Function Calling**：通过 `--jinja` 工具调用驱动交互式**全屋智能家居沙盘**（4 房间、10 台设备、5 种一键场景、闹钟提醒与实时事件日志），支持单句多设备并行控制，同时无缝支持日常知识问答与自然闲聊。
- **长语音（长 TTS）流式输出 + 全程实时打断（Barge-in）**：
  - 家居控制与简短问答保持 1–3 句低延迟响应；当要求讲故事、详细菜谱、旅行攻略、长篇科普或放松引导时，自动流式分段输出 **250–400+ 字 / 56–85 秒连续 48 kHz 语音**（0% 削波、不断音）。
  - 完整跟踪浏览器音频播放窗口，即使长语音仍在播报中，随时开口即可触发高阈值 Silero VAD 打断，立即中止服务端 TTS socket 并清空浏览器播放队列。
- **双交互模式顶栏一键切换**：
  - **免唤醒连续对话**：说完即应答。
  - **唤醒词模式**：支持「小爱同学 / 你好小爱」唤醒（预缓存 RAM 提示音，实测响应 **2 ms**），唤醒后开启 20 秒免重复唤醒追问窗口，支持单句直达（「小爱同学，把卧室空调调到 26 度」）与「你先休息吧」优雅休眠。
- **VoxCPM2 男女双音色零样本续写克隆（48 kHz PCM）**：顶栏一键切换 **女声 · 温柔助手** / **男声 · 沉稳播音**，启用精准 `ref_text` 续写式克隆与响度归一化参考音频，兼顾首包速度与多轮音色一致性。
- **局域网浏览器直连**：提供 HTTPS (`:8099`) 与 HTTP (`:8098`) 双入口，内置 AudioWorklet 16 kHz 采集与 48 kHz 无缝流式播放。

---

## 界面预览

| 总览与语音交互 | 语音控制智能家居沙盘 |
| :---: | :---: |
| ![总览界面](docs/media/01-overview.png) | ![智能家居控制](docs/media/02-smarthome-control.png) |

| 日常语音闲聊与提醒管理 | AX8860P 设备监控面板 |
| :---: | :---: |
| ![闲聊与提醒](docs/media/03-chat-and-reminders.png) | ![设备监控](docs/media/04-device-monitor.png) |

---

## 系统架构

```mermaid
flowchart LR
    MIC["浏览器麦克风 (AudioWorklet 16kHz PCM16)"] -->|WSS :8099 / WS :8098| VAD["Silero VAD v6.3 (CPU 32ms帧 + 高阈值打断)"]
    VAD --> ASR["Qwen3-ASR-1.7B (AX8860 NPU :18081)"]
    ASR --> GATE["唤醒门控 WakeWordGate (连续 / 唤醒词)"]
    GATE --> LLM["Qwen3.6-35B-A3B NVFP4 256K (AX8860 NPU :18082)"]
    LLM <-->|OpenAI Function Calling| HOME["智能家居沙盘 SmartHomeState (10设备 / 5场景 / 提醒)"]
    LLM -->|SSE UTF-8 流式分句| CHUNK["StreamingSentenceChunker (口语清洗)"]
    CHUNK --> TTS["VoxCPM2 48kHz 流式 TTS (AX8860 NPU :18083)"]
    TTS -->|200ms PCM16 二进制帧| SPK["浏览器 Web Audio 48kHz 播放器"]
    HOME -->|实时状态推送| UI["Web 沙盘与设备监控面板"]
```

### 关键工程优化

1. **VoxCPM2 续写式音色锁定 + 低延迟平衡**：采用 2.4–3.1s 峰值归一化（0.85）干净 16 kHz 参考音频并开启精确 `ref_text` 续写克隆，首包保持约 450 ms 级响应同时显著收窄音色漂移；配合 `14–78` 字合理分句区间与动态 `max_steps` 上限（240 步），避免极短残片漂移和长句截断。
2. **原始历史保留 + Epoch 半折裁剪保护 256K KV Cache**：会话历史保留精确原始 LLM 文本（仅在 TTS/UI 输出侧做口语清洗），160 轮 / 320K 字符内零裁切，确保 Qwen3.6 LCP 前缀缓存精确命中。
3. **预缓存唤醒/休眠提示音**：启动时预生成男女声应答音频常驻内存，纯唤醒响应延迟 **< 5 ms**。
4. **全局 NPU 串行调度锁 (`AX_NPU_SERIALIZE=1`) + 可中断 Socket**：避免 ASR / LLM / TTS 同时抢占 4 核 NPU；触发打断时立刻关闭在途 HTTP socket 并清空浏览器播放队列。
5. **跨进程沙盘状态同步**：通过原子 JSON 文件（`data/home_state.json`）在 HTTP (`:8098`) 与 HTTPS (`:8099`) 双实例之间自动同步设备与提醒状态。

---

## AX8860P 实机性能与资源占用

测试平台：AX8860P 开发板（4 核 NPU、16 核 ARM64 CPU、48 GiB CMM、16 GiB OS）。

### 1. 资源占用明细（三模型常驻 + 256K 上下文）

#### CMM 显存占用（总计 `48.00 GiB`）

| 服务 / 模块 | CMM 占用 | 占比 | 说明 |
| :--- | ---: | :---: | :--- |
| **`ax-voice-llm`**（Qwen3.6-35B-A3B NVFP4, 256K） | **24.35 GiB** (`24,934 MiB`) | 50.7% | NVFP4 权重 + 256K E4M3 KV + 计算图缓冲 |
| **`qwen3-asr`**（Qwen3-ASR-1.7B BF16+Q8_0） | **4.52 GiB** (`4,627 MiB`) | 9.4% | 音频编码器 + 1.7B 解码器 |
| **`ax-voice-tts`**（VoxCPM2 BaseLM+Acoustic+VAE） | **2.87 GiB** (`2,944 MiB`) | 6.0% | 流式语音合成全栈 |
| SDK / 系统驱动预留（VDEC/JDEC/VGP 等） | **0.27 GiB** (`275 MiB`) | 0.6% | 系统常驻 |
| **合计已用 / 剩余可用** | **32.01 / 48.00 GiB** | **66.7%** | **剩余 `15.99 GiB`** |

#### OS 内存与 CPU 占用（16 核 ARM64 / `15.65 GiB` OS RAM）

| 运行模块 / 状态 | OS 内存 (PSS) | 整机 CPU 占用（16 核口径） | 说明 |
| :--- | ---: | :---: | :--- |
| **`ax-voice-tts`**（VoxCPM2） | **3,354 MiB** (3.28 GiB) | 推理时 **3.0%** (`0.48 核`) | 主力计算在 NPU |
| **`ax-voice-llm`**（Qwen3.6-35B 256K） | **2,686 MiB** (2.62 GiB) | 推理时 **3.3%** (`0.53 核`) | 含 `--cache-ram 2048` 内存前缀缓存 |
| **`qwen3-asr`**（Qwen3-ASR-1.7B） | **1,012 MiB** (0.99 GiB) | 识别时 **6.9%** (`1.11 核`) | mel 预处理，单次约 0.4s |
| **`ax-voice-assistant-https`**（`:8099`） | **269 MiB** (0.26 GiB) | 实时 VAD **~7.1%** (`1.13 核`) | 含 Silero VAD v6.3（装 `onnxruntime` 可自动切 ONNX） |
| **`ax-voice-assistant`**（`:8098`） | **51 MiB** (0.05 GiB) | 空闲 **<0.1%** | HTTP 入口 |
| **整机汇总** | **本方案 7.20 GiB / 整机可用 8.25 GiB** | **空闲 0.4–1.5%** | `load average ~18` 系 NPU 驱动 `D` 态中断等待线程，非 CPU 负载 |

### 2. 256K 上下文 100 轮日常生活 + 长 TTS 压力测试

完整原始报告见 [docs/stress_100turns_report.json](docs/stress_100turns_report.json)（单一连续 WebSocket 会话跑满 100 轮全天生活对话，含 11 轮长 TTS、10 轮真实语音 VAD+ASR、38 轮家居工具调用、3 轮跨百轮记忆回溯及百轮后长语音打断）：

| 压测维度 | 实测结果 | 备注 |
| :--- | :---: | :--- |
| **总通过率** | **100 / 100 PASS（0 失败 / 0 异常）** | 连续运行 17 分 43 秒（1,063.4 s） |
| **上下文累计峰值** | **20,252 tokens**（296 条消息，零截断） | 第 84 轮即突破 16K，实证 256K 必要性 |
| **LLM 生成均速** | **55.9 tokens/s** | 19K–20K 上下文下仍保持 50–67 t/s |
| **长 TTS 输出（11/11 PASS）** | **257–413 字 / 56.2–85.1 秒 / 8–13 段** | 平均 305.2 字、64.4 秒连续流式播报 |
| **累计合成语音** | **2,353.8 秒（39.2 分钟）48 kHz PCM** | 11,196 字，**最大削波率 `0.0%`** |
| **跨百轮记忆回溯（3/3 PASS）** | Turn 38 / 68 / 96 全部准确命中 | 第 96 轮准确回忆第 2 轮及第 49 轮细节 |
| **百轮后长语音实时打断** | **PASS**（1.60s 处插话立刻中断并执行指令） | 20K+ 上下文下打断依旧灵敏 |
| **CMM 显存 / NPU 温度** | `31.45 → 32.01 GiB` / 峰值 **41.3 °C** | **T50 → T100 显存漂移 `+0.00 GiB`** |

### 3. 单轮核心延迟指标（[docs/e2e_board_report.json](docs/e2e_board_report.json)）

| 测试场景 | 音色 | ASR | LLM 推理 (速度) | TTS 首块 | 端到端首声 TTFA | 结果 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 多设备并行控制（开空调 24°C + 暖光） | 女声 | 402 ms | 2622 ms (57.6 t/s) | 545 ms | 3.44 s | PASS |
| 一键场景切换（开启影院模式） | 男声 | 192 ms | 1501 ms (59.3 t/s) | 576 ms | **2.15 s** | PASS |
| 日常语音科普问答（天空为什么是蓝色） | 男声 | 321 ms | 816 ms (59.6 t/s) | 754 ms | **1.60 s** | PASS |
| 唤醒词 5 项全套（拒识 / 唤醒 / 追问 / 休眠 / 单句直达） | 女声 | ~200 ms | 缓存命中 | **2.0 ms** (唤醒) | **2.0 ms** (唤醒) | 5/5 PASS |
| 10 轮男女声交替稳定测试 | 交替 | — | 闲聊 784–899 ms / 57.9 t/s | 418–696 ms | 闲聊 **1.25–1.37 s**<br>单工具 **1.94–2.34 s** | 10/10 PASS |

---

## 快速部署与使用

### 1. 获取 AX8860P 端侧模型（Hugging Face）与安装依赖

在 AX8860P 开发板上从 Hugging Face 下载以下三个官方预编译 llama.cpp 模型包（默认推荐放在 `/opt/models/`，也可通过环境变量指定任意路径）：

- **ASR（`:18081`）**：[AXERA-TECH/Qwen3-ASR-1.7B-AX8860-llama.cpp](https://huggingface.co/AXERA-TECH/Qwen3-ASR-1.7B-AX8860-llama.cpp)
- **LLM（`:18082`，256K 上下文）**：[AXERA-TECH/Qwen3.6-35B-A3B-AX8860-llama.cpp](https://huggingface.co/AXERA-TECH/Qwen3.6-35B-A3B-AX8860-llama.cpp)
- **TTS（`:18083`）**：[AXERA-TECH/VoxCPM2-AX8860-llama.cpp](https://huggingface.co/AXERA-TECH/VoxCPM2-AX8860-llama.cpp)

```bash
# 0. 从 Hugging Face 下载三套模型包到 /opt/models/
mkdir -p /opt/models
huggingface-cli download AXERA-TECH/Qwen3-ASR-1.7B-AX8860-llama.cpp --local-dir /opt/models/Qwen3-ASR-1.7B-AX8860-llama.cpp
huggingface-cli download AXERA-TECH/Qwen3.6-35B-A3B-AX8860-llama.cpp --local-dir /opt/models/Qwen3.6-35B-A3B-AX8860-llama.cpp
huggingface-cli download AXERA-TECH/VoxCPM2-AX8860-llama.cpp --local-dir /opt/models/VoxCPM2-AX8860-llama.cpp

# 1. 下载 Release 包或克隆项目到板端并安装 Python 依赖
git clone https://github.com/AXERA-TECH/ax-voice-assistant.git /opt/ax-voice-assistant
cd /opt/ax-voice-assistant
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. 一键生成自签名 HTTPS 证书、注册 systemd 服务并启动
# 如模型或虚拟环境位于其他目录，可通过环境变量覆盖：
LLM_MODEL_DIR=/opt/models/Qwen3.6-35B-A3B-AX8860-llama.cpp \
TTS_MODEL_DIR=/opt/models/VoxCPM2-AX8860-llama.cpp \
bash /opt/ax-voice-assistant/deploy/install-board.sh
```

### 2. 打开浏览器开始语音对话

- **语音实时对话（推荐，支持局域网麦克风）**：`https://<BOARD_IP>:8099/`
  > 首次访问自签名证书页面时，在 Chrome/Edge 点击「高级」→「继续前往」，允许麦克风权限即可开始实时全双工对话。
- **局域网文本/沙盘快速预览**：`http://<BOARD_IP>:8098/`

### 3. 推荐体验话术

- **多设备并行控家居**：*「把客厅空调打开，调到 24 度，再把客厅灯调成暖光」*
- **场景一键联动**：*「开启影院模式」* / *「我回家了」* / *「开启办公模式」* / *「准备睡觉了」*
- **长语音流式输出（长 TTS）**：*「给我讲一个 300 字左右温馨有趣的太空小猫睡前故事」* / *「详细教我怎么做家常红烧肉」*
- **唤醒词与实时打断**：切到「唤醒词模式」说 *「小爱同学」* → 追问 *「把卧室空调调到 26 度」* → *「你先休息吧」*；或在播报长故事途中直接开口 *「停一下，把书房台灯打开」*。

---

## 项目结构

```text
ax-voice-assistant/
├── VERSION                             # 当前版本 (0.2.1)
├── LICENSE                             # MIT License
├── THIRD_PARTY_NOTICES.md              # 第三方组件与模型许可声明
├── CHANGELOG.md                        # 版本变更记录
├── .github/workflows/                  # CI 自动化校验与 Release 自动打包发布
├── app/
│   ├── config.py                       # 环境变量与 VAD/LLM/TTS 参数配置
│   ├── engines.py                      # ASR / LLM (SSE+Tools) / VoxCPM2 流式客户端与 NPU 串行锁
│   ├── smarthome.py                    # 智能家居沙盘状态机 (10设备/5场景/提醒/跨进程同步)
│   ├── wakeword.py                     # 连续对话与唤醒/追问/休眠门控
│   ├── chunker.py                      # 口语清洗与低延迟流式分句器
│   ├── vad.py                          # Silero VAD v6.3 流式端点检测与高阈值打断检测
│   ├── session.py                      # 全双工 WebSocket 会话调度与 KV 缓存友好历史管理
│   └── main.py                         # FastAPI REST + WebSocket 入口
├── web/                                # 暗色青光主题前端 (AudioWorklet 采集 + 48kHz 播放 + 家居沙盘)
├── voices/                             # VoxCPM2 男女声归一化参考音频 (16kHz PCM16 + ref_text)
├── deploy/                             # AX8860P systemd 服务模板与 install-board.sh
├── tests/                              # 单元测试与 WebSocket 集成测试 (pytest)
├── scripts/
│   ├── package.sh                      # Release 发布包构建脚本
│   ├── test_e2e_board.py               # 真机全链路语音 E2E + 唤醒词 + 打断 + 10 轮测试
│   ├── stress_100turns_board.py        # 256K 上下文 100 轮日常生活 + 长 TTS 压力测试
│   └── capture_demo_media.py           # Playwright 自动化 UI 验证与截图/GIF 录制
└── docs/
    ├── e2e_board_report.json           # 真机 E2E 测试报告
    ├── stress_100turns_report.json     # 100 轮日常生活 + 长 TTS 压测原始报告
    └── media/                          # 实机截图与 demo.gif
```

---

## 端口与常用运维命令

| Systemd 服务 | 端口 | 说明 |
| :--- | :---: | :--- |
| `qwen3-asr.service` | `18081` | Qwen3-ASR-1.7B 语音识别 |
| `ax-voice-llm.service` | `18082` | Qwen3.6-35B-A3B NVFP4 (`-c 262144 --jinja --reasoning off --spec-type draft-mtp`) |
| `ax-voice-tts.service` | `18083` | VoxCPM2 流式语音合成 |
| `ax-voice-assistant.service` | `8098` | HTTP Web UI & WebSocket 编排器 |
| `ax-voice-assistant-https.service` | `8099` | HTTPS Web UI & WSS 编排器（浏览器麦克风入口） |

```bash
# 查看全部 5 个服务状态
systemctl status qwen3-asr ax-voice-llm ax-voice-tts ax-voice-assistant ax-voice-assistant-https --no-pager

# 健康检查（含模型连通性、256K 上下文、预热状态与 AX8860P CMM/温度）
curl -sk https://127.0.0.1:8099/health | python3 -m json.tool

# 重置智能家居沙盘到默认初始状态
curl -sk -X POST https://127.0.0.1:8099/api/home/reset
```

---

## 测试与验证

```bash
# 1. 本地单元与 WebSocket Mock 集成测试
pytest -q

# 2. 前端语法校验
node --check web/app.js && node --check web/pcm-worklet.js

# 3. 真机全链路语音 E2E 测试
python3 scripts/test_e2e_board.py <BOARD_IP>

# 4. 256K 上下文 100 轮日常生活 + 长 TTS 压力测试
python3 scripts/stress_100turns_board.py <BOARD_IP>

# 5. Playwright 自动化界面验证与截图/GIF 录制
python3 scripts/capture_demo_media.py https://<BOARD_IP>:8099/
```

---

## 关联项目与模型获取

| 项目 / 模型 | 说明 |
| :--- | :--- |
| [AX8860 llama.cpp Collection](https://huggingface.co/collections/AXERA-TECH/ax8860-llamacpp) | AX8860P 官方 llama.cpp 模型包与启动脚本合集 |
| [Qwen3-ASR-1.7B-AX8860-llama.cpp](https://huggingface.co/AXERA-TECH/Qwen3-ASR-1.7B-AX8860-llama.cpp) | 本项目使用的实时语音识别模型（ASR） |
| [Qwen3.6-35B-A3B-AX8860-llama.cpp](https://huggingface.co/AXERA-TECH/Qwen3.6-35B-A3B-AX8860-llama.cpp) | 本项目使用的 35B MoE 对话与工具调用大模型（支持 256K 上下文） |
| [VoxCPM2-AX8860-llama.cpp](https://huggingface.co/AXERA-TECH/VoxCPM2-AX8860-llama.cpp) | 本项目使用的 48 kHz 流式语音合成与零样本音色克隆模型（TTS） |
| [ax-meeting](https://github.com/AXERA-TECH/ax-meeting) | AX8860 全离线实时会议助手（Web 界面视觉与部署体系参考） |
| [ax-model-manager](https://github.com/AXERA-TECH/ax-model-manager) | AX8860 板端模型启动与管理平台 |
| [tempmon](https://github.com/AXERA-TECH/tempmon) | AX8860 板端 CPU / NPU / CMM / 温度实时监控服务 |
| [VoxWeft.axera](https://github.com/BUG1989/VoxWeft.axera) | 端侧流式语音播放与 VoxCPM2 参考音色实践参考 |

---

## License 与致谢

### License

AX Voice Assistant 应用代码以 [MIT License](LICENSE) 发布。

模型权重不随本仓库分发，请通过上方 Hugging Face 链接自行获取，并遵守各模型卡对应的 License 与使用条款。完整第三方组件与模型许可声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

### 致谢

感谢以下优秀的开源项目、模型与社区贡献者：

- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [Qwen3 / Qwen3.6 / Qwen3-ASR](https://github.com/QwenLM/Qwen3)
- [OpenBMB / VoxCPM2](https://huggingface.co/openbmb/VoxCPM2)
- [Silero VAD](https://github.com/snakers4/silero-vad)
- [FastAPI](https://github.com/fastapi/fastapi) / [Uvicorn](https://github.com/encode/uvicorn)
- [PyTorch](https://github.com/pytorch/pytorch)
- [ax-meeting](https://github.com/AXERA-TECH/ax-meeting) / [VoxWeft.axera](https://github.com/BUG1989/VoxWeft.axera)

---

## 版本记录

完整变更日志见 [CHANGELOG.md](CHANGELOG.md)。

- **v0.2.1**：新增 GitHub Actions CI 自动检查与 Release 打包发布流水线、完善 `THIRD_PARTY_NOTICES.md`、`CHANGELOG.md`、License 与致谢以及 Hugging Face 模型获取路径，发布首个公开 Release 包。
- **v0.2.0**：项目正式定名 `ax-voice-assistant`；Qwen3.6-35B-A3B 升级至完整 **256K 上下文 (`-c 262144`)**；打通 **长 TTS 流式语音输出**与全播放窗口打断保护；开启 VoxCPM2 `ref_text` 续写克隆 + 响度归一化参考音频加固音色一致性；通过真机 **100 轮日常生活 + 长 TTS 压力测试**（100/100 PASS）。
- **v0.1.0**：完成 AX8860P 全离线实时语音助手首版（Silero VAD + Qwen3-ASR-1.7B + Qwen3.6-35B-A3B NVFP4 + VoxCPM2 双音色 + 智能家居沙盘 + 唤醒词/连续双模式 + 实时打断）。
