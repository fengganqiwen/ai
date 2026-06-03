# 使用说明

## 页面入口

启动服务后访问：

```text
http://127.0.0.1:8000
```

系统会根据登录状态跳转到 `/login` 或 `/app`。

## 认证接口

注册：

```http
POST /api/auth/register
Content-Type: application/json

{
  "username": "demo_user",
  "password": "123456",
  "auto_login": true
}
```

登录：

```http
POST /api/auth/login
Content-Type: application/json

{
  "username": "demo_user",
  "password": "123456",
  "auto_login": true
}
```

查看当前用户：

```http
GET /api/auth/me
```

退出登录：

```http
POST /api/auth/logout
```

## 健康检查

```http
GET /health
```

重点字段：

- `ready`：整体服务是否就绪。
- `rag_ready`：RAG 管线是否初始化成功。
- `milvus_ok`：Milvus 是否可连接。
- `ollama_ok`：Ollama 是否可连接。
- `cv.model_exists`：YOLO 权重文件是否存在。
- `startup_error` / `last_error`：最近的启动或运行错误。

## RAG 问答

```http
POST /api/chat
Content-Type: application/json

{
  "question": "高血压患者日常需要注意什么？"
}
```

返回字段：

- `answer`：模型回答。
- `sources`：命中的本地资料片段。
- `safety_notice`：医疗安全提示。
- `used_context`：是否使用了本地检索上下文。
- `answer_mode`：`rag` 或 `direct_fallback`。
- `fallback_reason`：进入保底回答的原因。

## 重建知识库索引

扫描 `docs/` 下的 `.md` 和 `.txt` 文档并写入 Milvus：

```http
POST /admin/reindex?rebuild=false
```

删除并重建 Milvus collection：

```http
POST /admin/reindex?rebuild=true
```

`rebuild=true` 适合首次导入、文档大量变化或旧索引需要清理的场景。

## 图像检测

调用前需要设置 `MEDICAL_CV_MODEL_PATH` 指向本地 YOLO 权重。

```http
POST /api/cv/detect-image?conf=0.5&iou=0.45
Content-Type: image/jpeg
```

请求体直接发送图片二进制。支持 JPG、PNG、BMP 等 OpenCV 可解析的常见格式，单张图片最大 20MB。

返回中包含检测框、类别、置信度和 base64 标注图。

## 日志

查看最近日志：

```http
GET /admin/logs?lines=200
```

日志默认写入：

```text
logs/app.log
```

提高日志详细程度：

```powershell
$env:LOG_LEVEL="DEBUG"
python app.py
```
