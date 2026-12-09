# Inference Engineering Portfolio / 推理工程作品集

面向 AMD MI300X / ROCm 的推理工程作品集：记录已验证的部署路径、实测数据、测评方法和排障经验，覆盖语言、视频、图像、语音、OCR 与向量检索。

**当前重点**：MI300X 上 4 条文本推理路线（llama.cpp / vLLM / SGLang / Ollama）完成 E1–E4；vLLM FP8 在 8K/C8 约 108.58 tok/s，llama.cpp Q4 显存峰值约 77.6 GiB，SGLang FP8 启动约 91 s。关键数字见[实测摘要](#共用测评与记录)，完整矩阵见 [Qwen3.8-Flash-Next 项目实测](llm/qwen3.8-flash-next/README.md)。

## 仓库目录

| 目录 | 主要功能 |
|---|---|
| `llm/` | 语言模型部署路线、模型索引、测试概要和各模型详细记录。 |
| `platforms/` | ModelScope、Hugging Face 的 API 调用、数据集实践与能力探索，以及模力方舟 / 沐曦的多模态云端部署、API 服务和排障记录。 |
| `results/` | 结构化基准结果和实验输出，不存放模型权重。 |
| `scripts/` | 可复现的启动脚本与 AMD Academy 示例。 |
| `video/` | 视频模型的部署脚本、配置和运行记录。 |
| `vision/` | 图片与视觉模型的路线规划和相关实践。 |

GPU 实例与网络对比见 [GPU_Instance.md](GPU_Instance.md)。

`platforms/` 按平台划分：`platforms/modelscope/` 与 `platforms/huggingface/` 各自维护 `model_inference/`（在线推理调用示例）、`datasets/`（数据集处理与微调实践）和 `capabilities/`（平台专区及模型能力边界记录）；`platforms/moark/metax/` 按考试主题记录沐曦云端模型部署与服务化实践。模型调用脚本按模型命名；共享 API 调用模板使用描述性名称。

## 模型平台与国产算力实践

完整入口见 [平台索引](platforms/README.md)。

| 平台 | 功能与记录 |
|---|---|
| [ModelScope](platforms/modelscope/README.md) | 模型推理 API 调用示例、数据集实践和平台能力记录。 |
| [Hugging Face](platforms/huggingface/README.md) | 模型推理 API、数据集及 Hub 平台能力探索。 |
| 模力方舟 / 沐曦 | 厂商适配环境下的单次推理、OpenAI 风格 API、产物保存和排障；六类主题入口如下。 |

### 模力方舟 / 沐曦

2026-10-22 已取得沐曦 L1 认证（用户确认）。六份文档保留各阶段的原始证据边界；认证通过不替代单项运行日志或统一性能测评。

| 主题 | 模型与功能 | 部署记录 |
|---|---|---|
| 文本生成 | Qwen3-0.6B、Qwen3-8B；Transformers 单次推理、vLLM API、SSH 隧道与模型名匹配 | [文本生成模型](platforms/moark/metax/文本生成模型.md) |
| 图像生成 | Z-Image-Turbo、Qwen-Image-2512；Diffusers 生图、KV Cache 绕过、系统内存 OOM 排障 | [图形生成模型](platforms/moark/metax/图形生成模型.md) |
| 语音识别 | Whisper、Qwen3-ASR-1.7B；音频转写、文本保存、FastAPI 上传识别 | [语音识别模型](platforms/moark/metax/语音识别模型.md) |
| 语音合成 | IndexTTS2、Qwen3-TTS Base；参考音频克隆、WAV 保存、base64 API 与采样率处理 | [语音合成模型](platforms/moark/metax/语音合成模型.md) |
| OCR | PaddleOCR-VL 示例跑通；FireRed-OCR 单次识别与上传 API 代码已整理，未归档运行结果 | [OCR模型](platforms/moark/metax/OCR模型.md) |
| 向量检索与重排 | Qwen3-Embedding-8B、Chroma、bge-reranker-v2-m3；1024 维接口、22 片入库及 Top-10 重排 | [部署向量化模型与向量数据库的使用](platforms/moark/metax/部署向量化模型与向量数据库的使用.md) |

这些记录同时覆盖预置模型目录核查、依赖与镜像匹配、模型管道选择、端口管理和 API 验收。不同硬件、精度和任务的结果分别记录，不直接混入下文 MI300X 的 E1–E4 框架测评。

## 推理引擎与部署流程

下表概括四种引擎在本项目中的典型模型接入与启动方式。模型格式和具体参数会随模型、框架版本与硬件路线变化。

| 推理引擎 | 运行方式 | 大致流程 |
|---|---|---|
| llama.cpp | 直接读取 GGUF；由 `llama-server` 加载模型并提供推理 API | `llama-server -m <模型.gguf>` → 加载权重与运行环境 → 服务就绪 |
| Ollama | 服务进程管理模型；本项目的 GGUF 路线通过 Modelfile 登记模型，并由 llama.cpp runner 推理 | `ollama serve` → `Modelfile` 指向 GGUF → `ollama create` 导入 → `ollama run` 或 API 首次请求时加载模型 |
| vLLM | 以模型仓库或本地检查点启动 serving engine；MI300X 路线使用 FP8 Safetensors，沐曦实践另含 BF16 文本与池化模型 | `vllm serve <模型仓库或路径>` → 加载权重并初始化引擎 → API 服务就绪 |
| SGLang | 以模型仓库或本地检查点启动 serving engine；本项目使用 FP8 Safetensors | `python -m sglang.launch_server --model-path <模型仓库或路径>` → 加载权重并初始化引擎 → API 服务就绪 |

llama.cpp 直接从 GGUF 文件启动；Ollama 在推理前增加服务管理、模型登记和导入步骤，`ollama serve` 就绪不代表模型已经加载，通常要等首次 `run` 或 API 请求。vLLM 与 SGLang 则在启动 serving engine 时加载模型并进行运行时初始化。因而比较启动时间时，应把 Ollama 的服务启动、一次性导入、模型冷加载分开记录；并注明 GGUF Q4/Q5 与 FP8 Safetensors 的精度差异。当前项目的结果代表端到端部署路线取舍，不是单独的推理引擎排名。

### Ollama 与 llama.cpp 的关系

本项目的 Ollama 路线和 llama.cpp 路线使用同一份 `UD-Q4_K_XL` GGUF。Ollama 的 `ollama ps` 显示 runner 为 `llamacpp`，说明实际 GGUF 推理由 llama.cpp runner 执行；Ollama 在其上提供模型登记、blob 存储、服务生命周期、OpenAI-compatible API 和并发调度。直接 llama.cpp 路线则由 `llama-server` 直接加载 GGUF。两者的对比口径是同一 GGUF 上的两条服务部署路线，启动指标需要分别记录 API ready、模型加载和首次请求。

## 语言大模型

语言模型分支的模型索引和实测概要见 [llm/README.md](llm/README.md)。

### Qwen3.8-Flash-Next

| 后端路线 | 状态 | 部署记录 |
|---|---|---|
| llama.cpp + GGUF UD-Q4_K_XL / UD-Q5_K_XL | E1–E4 已完成 | [llama.cpp](llm/qwen3.8-flash-next/llama.cpp.md) |
| vLLM + FP8 Safetensors | E1–E4 已完成 | [vLLM](llm/qwen3.8-flash-next/vllm.md) |
| SGLang + FP8 Safetensors | E1–E4 已完成；32K 使用 Triton attention backend | [SGLang](llm/qwen3.8-flash-next/sglang.md) |
| Ollama + GGUF UD-Q4_K_XL | E1–E4 完成；daemon API ready 中位数 1.088 s，首次模型请求墙钟 82.471 s | [Ollama](llm/qwen3.8-flash-next/ollama.md) |

关键数字见[实测摘要](#共用测评与记录)，完整矩阵、P95、显存与启动记录见 [Qwen3.8-Flash-Next 项目实测](llm/qwen3.8-flash-next/README.md)。

选型边界：

- **显存优先**：llama.cpp / Ollama + Q4，峰值约 77.6 GiB。
- **高并发**：vLLM + FP8，8K/C8 约 108.58 tok/s；32K/C4 约 72.29 tok/s。
- **启动速度**：SGLang + FP8 约 91 s；vLLM 约 202 s（配置与缓存状态不同，不能全归因于框架）。
- **未测项**：SGLang 的 C4/C8、65K 长上下文；不据此推断上限。

llama.cpp/Ollama 使用 GGUF Q4，vLLM/SGLang 使用 FP8 Safetensors；这些是端到端部署路线取舍，不是纯框架排名。

## 视频

### Wan2.2-T2V-A14B

文生视频路线已跑通，运行记录见 [Wan2.2-T2V-A14B](video/wan2.2-t2v-a14b/record.md)。

### Wan2.2-TI2V-5B

文本 / 图像生视频路线待开始，运行记录见 [Wan2.2-TI2V-5B](video/wan2.2-ti2v-5b/record.md)。

## 图片与视觉

`vision/` 模块仍处于路线规划阶段，见 [vision/README.md](vision/README.md)。已完成的模力方舟 / 沐曦生图实践记录在 [图形生成模型](platforms/moark/metax/图形生成模型.md)，OCR 方案与证据边界见 [OCR模型](platforms/moark/metax/OCR模型.md)。

## 共用测评与记录

### MI300X 文本推理实测摘要（Qwen3.8-Flash-Next）

| 路线 | 权重 / 精度 | 单并发 512/4096/8192 (tok/s) | C8 512/4096/8192 (tok/s) | 32K/C4 (tok/s) | 显存证据 | 启动到就绪（中位数） |
|---|---|---:|---:|---:|---|---:|
| llama.cpp | UD-Q4_K_XL | 38.58 / 35.52 / 34.81 | 117.92 / 70.02 / 65.10 | 20.21，P95 89.12 s | E1 峰值约 77.6 GiB | 81.59 s |
| vLLM | FP8 | 35.91 / 34.50 / 35.20 | 116.77 / 101.77 / 108.58 | 72.29，P95 14.22 s | 模型文件约 173 GiB；无同口径峰值 | 202.10 s |
| SGLang | FP8 | 37.63 / 35.17 / 35.16 | 未测（仅 C2） | 34.81（C1） | 整卡峰值 173.5–174.6 GiB | 91.21 s |
| Ollama | UD-Q4_K_XL | 34.85 / 34.00 / 33.36 | 85.99 / 61.46 / 50.70 | 31.76（C1） | 整卡峰值 77.76–77.82 GiB | API 1.09 s；首次请求 82.47 s |

注：

- 单并发为 512 / 4096 / 8192 目标上下文的 completion 聚合吞吐，每请求最多生成 256 tokens；实际 prompt 约 433 / 2,801 / 5,507 tokens。
- C8 为并发 8 的 completion 吞吐；SGLang 本轮只测到 C2，C4/C8 标为未测。
- 32K/C4 只有 llama.cpp 与 vLLM 有数据；SGLang/Ollama 为 32K/C1。
- llama.cpp/Ollama 使用 GGUF Q4，vLLM/SGLang 使用 FP8 Safetensors；这是端到端部署路线比较，不是纯框架排名。
- 完整矩阵、P95、显存与启动记录见 [Qwen3.8-Flash-Next 项目实测](llm/qwen3.8-flash-next/README.md)。

### 记录位置

| 内容 | 位置 | 用途 |
|---|---|---|
| 模型索引与分支实测概要 | [llm/README.md](llm/README.md) | 汇总语言模型路线，方便横向查看 |
| 模型和后端详细记录 | 各模型项目目录 | 记录部署步骤、参数、结果和限制 |
| 结构化结果 | [results/](results/) | 保存环境信息和聚合指标 |

历史测评工具已移除，结果保留在 `results/` 和各模型项目页。比较结果应标明模型版本、硬件、软件栈、权重格式与精度、上下文和并发设置；权重表示或精度不同的路线按端到端部署方案解读，缺少数据的项目标为“未测”，不据此推断能力上限。

## 实验运行与记录

使用一个本地 VS Code 工作区，通过 SFTP 在本地与服务器之间同步文件；连接地址、账号和密钥路径仅保留在本机，不提交仓库。同步前确认目标路径和方向，避免覆盖服务器上的新改动。训练/推理放在 `tmux` 会话中运行，标准输出和错误写入日志并保留退出码；长任务使用独立窗口，便于断线后查看进度和排查。

AMD Academy 的 CUDA 示例使用 [启动脚本](scripts/amd-academy/run_257_gemma4.sh)：在 tmux 中从仓库根目录执行 `bash scripts/amd-academy/run_257_gemma4.sh`，通过 `tail -f /root/tmp/logs/<日志文件名>` 查看输出；日志和模型结果默认在临时目录，需留存的内容应在实例结束前备份。CPU 示例使用 [CPU 脚本](scripts/amd-academy/cpu_257_gemma4.py)和[启动脚本](scripts/amd-academy/run_cpu_257_gemma4.sh)，默认小样本试跑；加 `--full` 执行完整样本，通过 `GEMMA_CPU_OUTPUT_DIR` 指定结果目录、`PYTHON_BIN` 选择虚拟环境中的 Python。两种启动脚本都用 `bash` 执行。

## 公开与维护边界

- 不提交模型权重、视频 / 图片大文件、临时日志、云端 URL、Cookie 或访问令牌。
- 运行 API 示例前，通过环境变量注入凭据，例如 MODELSCOPE_API_TOKEN，不要把令牌写入源文件。
- 仓库已公开；当前未附开源许可证，复用前请先确认授权。
