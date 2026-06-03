# 本地医疗 RAG + CV 门户

这是一个基于 FastAPI 的本地医疗问答与图像检测项目。系统包含登录注册、医学知识库检索增强生成（RAG）、Ollama 本地大模型回答、Milvus 向量检索，以及基于 YOLO 的医学图像检测接口。

这个仓库是适合上传 GitHub 的轻量版：只保留核心代码、前端页面、少量示例知识库和说明文档，不包含完整 cMedQA2 数据集、模型权重、训练输出、日志或本地账号数据库。

## 功能

- Web 登录注册与会话管理。
- 本地 Markdown/TXT 医学资料入库。
- Milvus 向量检索 + 可选 rerank + Ollama 生成回答。
- RAG 不可用时自动使用 Ollama 保底回答。
- 上传图片并调用 YOLO 权重进行检测。
- `/health`、日志查看、手动重建索引等管理接口。

## 目录结构

```text
.
├── app.py
├── rag/
├── static/
├── docs/
│   ├── 医疗安全规则.md
│   └── sample/
├── data/
├── convert_cmedqa2.py
├── requirements.txt
├── .env.example
├── DATA_AND_MODELS.md
└── USAGE.md
```

## 快速开始

建议使用 Python 3.10 或 3.11。

```powershell
cd "F:\Project\My ai\medical-rag-cv-github"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

启动前需要准备 Ollama、Milvus、Embedding 模型。YOLO 图像检测权重如果暂时没有，可以先不配置，问答功能仍可调试。

PowerShell 示例：

```powershell
$env:OLLAMA_BASE_URL="http://localhost:11434/v1"
$env:OLLAMA_MODEL="deepseek-r1:7b"
$env:MILVUS_HOST="localhost"
$env:MILVUS_PORT="19530"
$env:MEDICAL_RAG_EMBEDDING_MODEL="D:\models\Qwen\Qwen3-Embedding-0___6B"
$env:MEDICAL_RAG_RERANK_MODEL="D:\models\BAAI\bge-reranker-v2-m3"
$env:MEDICAL_CV_MODEL_PATH="D:\models\medical-cv\best.pt"
python app.py
```

浏览器访问：

```text
http://127.0.0.1:8000
```

首次进入页面后注册一个本地账号。账号数据会写入 `data/auth.db`，该文件不会上传 GitHub。

## 导入示例知识库

项目自带 `docs/sample/` 下的少量示例 Markdown，可用于首次验证 RAG 流程。登录后调用：

```text
POST /admin/reindex?rebuild=true
```

如果启动时希望自动扫描 `docs/`，可设置：

```powershell
$env:MEDICAL_RAG_AUTO_INGEST="1"
python app.py
```

完整 cMedQA2 数据集的准备方式见 [DATA_AND_MODELS.md](DATA_AND_MODELS.md)。

## 常见问题

`/health` 返回 `ready=false`：通常是 Milvus 未启动、Embedding 模型路径错误、依赖未安装，或 Ollama 不可访问。查看返回中的 `startup_error` 和 `last_error`。

图像检测提示模型不存在：设置 `MEDICAL_CV_MODEL_PATH` 指向本地 YOLO `.pt` 权重文件。

安装依赖很慢：`torch`、`modelscope`、`sentence-transformers` 和 `ultralytics` 体积较大，建议在稳定网络或国内镜像环境安装。

`.env.example` 不会自动生效：当前项目默认读取系统环境变量。可以在 PowerShell 中逐项设置，也可以自行加入 dotenv 加载逻辑。
