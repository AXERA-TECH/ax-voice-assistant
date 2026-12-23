# Third-Party Notices

AX Voice Assistant 应用代码以 MIT License 发布（见 [LICENSE](LICENSE)）。项目运行时依赖以下开源项目、端侧模型与工具，感谢相关作者与社区维护者。

> 说明：模型权重不随本仓库分发，请从 Hugging Face 下载，并遵守对应模型卡中的 License 与使用条款。下表 License 以各项目仓库/模型卡最新声明为准。

## 模型与权重（Hugging Face）

| 组件 | 用途 | AX8860 模型获取地址 | 上游来源 / License |
| :--- | :--- | :--- | :--- |
| **Qwen3-ASR-1.7B** | 实时语音识别（ASR） | [AXERA-TECH/Qwen3-ASR-1.7B-AX8860-llama.cpp](https://huggingface.co/AXERA-TECH/Qwen3-ASR-1.7B-AX8860-llama.cpp) | [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)（Apache-2.0，见模型卡） |
| **Qwen3.6-35B-A3B** | 256K 上下文对话与 Function Calling（LLM） | [AXERA-TECH/Qwen3.6-35B-A3B-AX8860-llama.cpp](https://huggingface.co/AXERA-TECH/Qwen3.6-35B-A3B-AX8860-llama.cpp) | [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)（Apache-2.0，见模型卡） |
| **VoxCPM2** | 48 kHz 流式语音合成与零样本克隆（TTS） | [AXERA-TECH/VoxCPM2-AX8860-llama.cpp](https://huggingface.co/AXERA-TECH/VoxCPM2-AX8860-llama.cpp) | [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2)（Apache-2.0，见模型卡） |
| **Silero VAD** | 端侧 32ms 流式语音活动与打断检测 | 自动由 `silero-vad` 包加载 | [snakers4/silero-vad](https://github.com/snakers4/silero-vad)（MIT） |

## 推理引擎与 Python 运行时

| 组件 | 用途 | License |
| :--- | :--- | :--- |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF 模型服务端推理框架 | MIT |
| [FastAPI](https://github.com/fastapi/fastapi) | HTTP / WebSocket 编排服务 | MIT |
| [Uvicorn](https://github.com/encode/uvicorn) | ASGI 服务器（HTTP / HTTPS） | BSD-3-Clause |
| [Starlette](https://github.com/encode/starlette) | ASGI / WebSocket 基础框架 | BSD-3-Clause |
| [PyTorch](https://github.com/pytorch/pytorch) | Silero VAD 推理运行时 | BSD-3-Clause |
| [NumPy](https://github.com/numpy/numpy) | 音频帧与数值处理 | BSD-3-Clause |
| [SciPy](https://github.com/scipy/scipy) | 音频重采样与信号处理 | BSD-3-Clause |
| [soundfile](https://github.com/bastibe/python-soundfile) | WAV 音频读写 | BSD-3-Clause |
| [requests](https://github.com/psf/requests) / [websockets](https://github.com/python-websockets/websockets) | 流式 HTTP / WebSocket 通信 | Apache-2.0 / BSD-3-Clause |

## 关联项目与参考

| 项目 | 用途 / 参考说明 | License |
| :--- | :--- | :--- |
| [AX8860 llama.cpp Collection](https://huggingface.co/collections/AXERA-TECH/ax8860-llamacpp) | AX8860P 模型合集与运行脚本 | 见各模型卡 |
| [ax-meeting](https://github.com/AXERA-TECH/ax-meeting) | AX8860 离线会议助手（Web 视觉与部署规范参考） | MIT |
| [ax-model-manager](https://github.com/AXERA-TECH/ax-model-manager) | AX8860 板端模型启动与管理平台 | MIT |
| [tempmon](https://github.com/AXERA-TECH/tempmon) | AX8860 板端 CPU / NPU / CMM / 温度监控 | MIT |
| [VoxWeft.axera](https://github.com/BUG1989/VoxWeft.axera) | 端侧流式语音与 VoxCPM2 参考音色实践 | 见仓库 |

## 说明

- 本仓库仅包含应用编排代码、前端静态资源、参考语音样本及部署脚本，不包含任何模型权重。
- 如您是相关上游项目作者并希望补充或更正上述声明，欢迎提交 Issue / PR。
