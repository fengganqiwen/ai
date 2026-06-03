# 数据与模型准备

这个 GitHub 轻量包不包含大文件。完整数据集、模型权重和训练结果需要在本地单独准备，并通过环境变量指向对应路径。

## 未上传的内容

以下内容被排除在仓库外：

- `cMedQA2-master/` 和 `cMedQA2-master.zip`
- `docs/cMedQA2_qa.md`
- `docs/cmedqa2_shards/`
- YOLO 训练数据、训练输出和 `.pt` 权重
- 本地账号库 `data/auth.db`
- 运行日志 `logs/`
- Python 缓存和 IDE 配置

这样做可以避免超过 GitHub 单文件限制，也避免上传本地隐私数据。

## Ollama

安装并启动 Ollama 后，准备一个本地聊天模型，例如：

```powershell
ollama pull deepseek-r1:7b
```

项目默认访问：

```text
http://localhost:11434/v1
```

可通过环境变量修改：

```powershell
$env:OLLAMA_BASE_URL="http://localhost:11434/v1"
$env:OLLAMA_MODEL="deepseek-r1:7b"
```

## Milvus

项目默认连接：

```text
localhost:19530
```

可通过环境变量修改：

```powershell
$env:MILVUS_HOST="localhost"
$env:MILVUS_PORT="19530"
```

如果你使用 Docker 启动 Milvus，请确保端口对当前机器可访问。

## Embedding 模型

RAG 初始化时会加载 `MEDICAL_RAG_EMBEDDING_MODEL` 指向的本地 ModelScope sentence embedding 模型。示例：

```powershell
$env:MEDICAL_RAG_EMBEDDING_MODEL="D:\models\Qwen\Qwen3-Embedding-0___6B"
```

该路径必须是本地已下载模型目录。

## Rerank 模型

Rerank 是可选能力。路径不存在时，系统会跳过 rerank，仍可使用向量检索结果。示例：

```powershell
$env:MEDICAL_RAG_RERANK_MODEL="D:\models\BAAI\bge-reranker-v2-m3"
```

## YOLO 图像检测权重

轻量包不包含训练好的 `.pt` 权重。准备好权重后设置：

```powershell
$env:MEDICAL_CV_MODEL_PATH="D:\models\medical-cv\best.pt"
```

如果未设置或路径不存在，`/api/cv/health` 会显示 `model_exists=false`，图像检测接口会返回模型缺失错误。

## cMedQA2 转换

下载并解压 cMedQA2 后，设置 `CMEDQA2_DIR` 指向包含以下文件的目录：

```text
question/question.csv
answer/answer.csv
```

PowerShell 示例：

```powershell
$env:CMEDQA2_DIR="D:\datasets\cMedQA2-master\cMedQA2-master"
python convert_cmedqa2.py
```

脚本会生成：

```text
docs/cmedqa2_shards/cMedQA2_qa_0001.md
docs/cmedqa2_shards/cMedQA2_qa_0002.md
...
```

这些分片仍然属于大规模生成数据，默认被 `.gitignore` 忽略。生成后可登录系统并调用：

```text
POST /admin/reindex?rebuild=true
```

## 最小可运行配置

仅验证 Web 页面和账号系统：

- 安装 Python 依赖。
- 运行 `python app.py`。
- 访问 `http://127.0.0.1:8000` 注册账号。

验证 RAG：

- 启动 Milvus。
- 启动 Ollama 并准备聊天模型。
- 设置 Embedding 模型路径。
- 调用 `/admin/reindex?rebuild=true` 导入 `docs/sample/`。

验证图像检测：

- 安装 `ultralytics` 和 `opencv-python`。
- 设置 `MEDICAL_CV_MODEL_PATH` 指向 `.pt` 权重。
- 上传图片调用 `/api/cv/detect-image`。
