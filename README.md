# 大模型 LoRA 微调与量化部署平台

一个覆盖 **数据处理 → LoRA 微调 → 模型量化（INT4 / INT8 / FP16）→ Docker 部署 → 实验记录管理** 全流程的大模型微调平台，基于 Qwen2.5-0.5B-Instruct 构建，提供 FastAPI 接口和 Gradio 可视化界面。

## 功能特性

- **数据处理**（`modules/data`）：支持 JSON / JSONL / CSV 格式的加载、清洗、按 8:2 划分训练集/验证集并保存
- **LoRA 微调**（`modules/finetune`）：基于 PEFT + Accelerate 对模型进行 LoRA 微调（默认作用于 `q_proj`、`v_proj`）
- **模型量化**（`modules/quantization`）：支持 bitsandbytes INT4（NF4 双重量化）、INT8，以及 FP16 转换
- **模型部署**（`modules/deployment`）：自动生成 Dockerfile 构建镜像，并生成 FastAPI 推理服务模板
- **实验管理**（`modules/management`）：记录微调实验历史，支持模型版本归档与删除
- **API 服务**（`api/main.py`）：将上述模块封装为 RESTful 接口
- **可视化界面**（`ui/app.py`）：基于 Gradio 的操作界面，覆盖全部流程
- **对话脚本**：`chat_finetuned.py` / `chat_finetuned_int4.py` 用于命令行多轮对话测试

## 项目结构

```
lora_platform/
├── api/
│   └── main.py                  # FastAPI 服务，整合各模块接口
├── ui/
│   └── app.py                   # Gradio 可视化界面（调用本地 API）
├── modules/
│   ├── data/data_processor.py   # 数据加载 / 清洗 / 划分 / 保存
│   ├── finetune/finetuner.py    # 模型加载、LoRA 配置、训练、保存
│   ├── quantization/quantizer.py# INT4 / INT8 / FP16 量化
│   ├── deployment/deployer.py   # Docker 镜像构建与 API 模板生成
│   └── management/manager.py    # 实验记录与模型版本管理
├── data/                        # 示例训练数据
│   ├── train.jsonl
│   ├── test.jsonl
│   └── 沐雪AI数据集.csv
├── models/                      # 本地模型存放目录（.gitignore 已忽略）
├── storage/                     # 实验记录存储（.gitignore 已忽略）
├── scripts/
│   └── start.ps1                # 启动 API 与 UI 的脚本（Windows PowerShell）
├── chat_finetuned.py            # 加载 LoRA 微调模型进行多轮对话
├── chat_finetuned_int4.py       # 加载 INT4 量化模型进行多轮对话
├── config.py                    # 全局配置（支持环境变量覆盖）
└── requirements.txt             # Python 依赖
```

## 环境要求

- **Python**：3.9+（按依赖版本建议使用 3.10 / 3.11）
- **GPU**：微调、量化、对话脚本需要 NVIDIA GPU（`bitsandbytes` 依赖 CUDA）；仅启动 API / UI 或运行数据模块可在 CPU 上完成
- **Docker**：仅部署模块需要
- **模型权重**：默认使用 `models/Qwen2___5-0___5B-Instruct`，仓库中不含权重（体积过大），需自行下载

## 快速开始

### 1. 克隆项目并安装依赖

```bash
git clone https://github.com/Orange-ke/lora_platform.git
cd lora_platform
pip install -r requirements.txt
```

> 如需 GPU 版 PyTorch，可先安装带 CUDA 的版本：
> `pip install torch==2.6.0+cu118 --extra-index-url https://download.pytorch.org/whl/cu118`

### 2. 准备模型

将 Qwen2.5-0.5B-Instruct 权重下载到 `models/Qwen2___5-0___5B-Instruct/`，或通过环境变量指定已有路径 / HuggingFace 模型名：

```bash
export DEFAULT_MODEL=/path/to/Qwen2.5-0.5B-Instruct
```

### 3. 启动服务

```bash
# 终端 1：启动 API 服务（默认 0.0.0.0:8000）
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000

# 终端 2：启动 UI 服务（默认 127.0.0.1:7864）
python ui/app.py
```

然后在浏览器打开 `http://127.0.0.1:7864`，按标签页依次完成：数据处理 → 模型微调 → 模型量化 → 模型部署 → 实验记录。

> Windows 用户也可以直接运行 `scripts/start.ps1`（需分两个终端分别执行）。

### 4. 命令行对话测试

```bash
# 与 LoRA 微调后的模型对话（读取 models/Qwen2___5-0___5B-Instruct_finetuned）
python chat_finetuned.py

# 与 INT4 量化后的模型对话（读取 models/Qwen2___5-0___5B-Instruct_finetuned_int4）
python chat_finetuned_int4.py
```

输入 `quit` 退出对话。两个脚本均默认使用 system 提示词"你是一个名为沐雪的AI女孩子"。

## 数据格式

数据文件每条记录包含 `system` 和 `conversation` 两个字段，`conversation` 为多轮问答列表：

```json
{
  "system": "你是一个名为沐雪的AI女孩子",
  "conversation": [
    {"human": "你好", "assistant": "你好呀！今天想聊点什么？"},
    {"human": "你会学东西吗？", "assistant": "会哦，我的学习能力可是很强的！"}
  ]
}
```

- **JSON**：上述记录组成的数组
- **JSONL**：每行一个上述 JSON 对象
- **CSV**：表头为 `system,conversation`，`conversation` 列为 Python 列表字符串

微调时数据会被拼接为 ChatML 格式（`<|im_start|>role ... <|im_end|>`）并进行训练。

## API 接口说明

服务启动后默认地址为 `http://localhost:8000`，交互式文档见 `http://localhost:8000/docs`。

| 方法 | 路径 | 参数 | 说明 |
|------|------|------|------|
| POST | `/upload-data` | `file`（表单文件） | 上传数据文件到 `data/` 目录 |
| POST | `/process-data` | `file_path` | 清洗数据并按 8:2 拆分，输出 `*_train.*` 与 `*_val.*` |
| POST | `/finetune` | `model_name`、`train_path`、`lora_rank`、`epochs`、`learning_rate` | 执行 LoRA 微调，模型保存到 `models/<模型名>_finetuned` |
| POST | `/quantize` | `model_path`、`precision`（`int4`/`int8`/`fp16`） | 量化模型，输出到 `<model_path>_<precision>` |
| POST | `/deploy` | `model_path`、`image_name` | 生成 Dockerfile 并构建镜像，同时生成 `api/main.py` 推理模板 |
| GET | `/experiments` | — | 获取实验记录列表 |
| GET | `/` | — | 服务信息与接口列表 |

调用示例：

```bash
# 处理数据
curl -X POST http://localhost:8000/process-data -F "file_path=data/train.jsonl"

# 微调
curl -X POST http://localhost:8000/finetune \
  -F "model_name=models/Qwen2___5-0___5B-Instruct" \
  -F "train_path=data/train_train.jsonl" \
  -F "lora_rank=8" -F "epochs=3" -F "learning_rate=0.0001"

# 量化
curl -X POST http://localhost:8000/quantize \
  -F "model_path=models/Qwen2___5-0___5B-Instruct_finetuned" \
  -F "precision=int4"
```

## 配置项

均可在 `config.py` 中查看，并支持通过环境变量覆盖：

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `DATA_DIR` | `data` | 数据目录 |
| `DEFAULT_MODEL` | `models/Qwen2___5-0___5B-Instruct` | 默认基座模型路径或名称 |
| `DEFAULT_LORA_RANK` | `8` | LoRA 秩 |
| `DEFAULT_EPOCHS` | `3` | 训练轮数 |
| `DEFAULT_LEARNING_RATE` | `1e-4` | 学习率 |
| `DEFAULT_PRECISION` | `int4` | 默认量化精度 |
| `DEFAULT_IMAGE_NAME` | `lora-finetuned-model` | 默认 Docker 镜像名 |
| `API_HOST` / `API_PORT` | `0.0.0.0` / `8000` | API 服务地址 |
| `UI_HOST` / `UI_PORT` | `127.0.0.1` / `7860` | UI 配置项（`ui/app.py` 中启动端口当前写死为 `7864`） |

## 各模块独立运行

每个模块文件都带有 `if __name__ == "__main__"` 演示代码，可单独执行验证：

```bash
python modules/data/data_processor.py      # 数据模块演示（CPU 可运行）
python modules/management/manager.py       # 管理模块演示（写入 storage/experiments.json）
python modules/finetune/finetuner.py       # 微调演示（需 GPU 和本地模型）
python modules/quantization/quantizer.py   # 量化演示（需 GPU 和本地模型）
python modules/deployment/deployer.py      # 部署演示（需 Docker，生成 api_template/main.py）
```

## 注意事项

- **模型权重不入库**：`models/`（约 966MB）已在 `.gitignore` 中忽略，克隆后需自行下载或通过 `DEFAULT_MODEL` 指定。
- **训练配置**：当前 LoRA 默认仅训练 `q_proj`、`v_proj`，最大序列长度 256，batch size 2，可在 `modules/finetune/finetuner.py` 中调整。
- **量化输出**：INT4/INT8 量化模型通过 bitsandbytes 在加载时量化并保存，运行时需在 GPU 环境配合 `BitsAndBytesConfig` 加载。
- **部署模板注意**：`/deploy` 接口调用 `generate_api_template("api")` 会写入 `api/main.py`，会覆盖现有的 API 服务入口文件，使用前请注意备份或修改输出路径。
- **实验记录**：保存在 `storage/experiments.json`，目录已在 `.gitignore` 中忽略，仅本地生效。
- **开发环境**：原项目在 Windows 上开发，脚本路径中可能残留 Windows 路径，macOS/Linux 下请按实际路径调整。
