"""Single-process FastAPI app for the local medical RAG + CV portal."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Cookie, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse
from pydantic import BaseModel, Field

from rag.auth import AuthError, AuthStore, AuthUser, SESSION_COOKIE_NAME
from rag.config import AUTO_INGEST_ON_STARTUP
from rag.cv_detector import CVDetectionService
from rag.llm_client import OllamaChatClient
from rag.logger import LOG_FILE, logger, read_recent_logs
from rag.pipeline import MedicalRAGPipeline
from rag.prompt import build_direct_messages
from rag.safety import build_safety_notice


BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML = BASE_DIR / "static" / "index.html"
LOGIN_HTML = BASE_DIR / "static" / "login.html"
AUTH_DB = BASE_DIR / "data" / "auth.db"

pipeline: MedicalRAGPipeline | None = None
fallback_llm: OllamaChatClient | None = None
auth_store = AuthStore(AUTH_DB)
cv_service = CVDetectionService()
startup_error = ""
last_error = ""


class AuthRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=6, max_length=128)
    auto_login: bool = False


class AuthResponse(BaseModel):
    username: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]]
    safety_notice: str
    used_context: bool
    answer_mode: str = "rag"
    fallback_reason: str = ""


class ReindexResponse(BaseModel):
    stats: dict[str, Any]


def _html_file(path: Path, missing_name: str) -> HTMLResponse:
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"{missing_name} not found")
    return HTMLResponse(path.read_text(encoding="utf-8"))


def _set_session_cookie(response: Response, token: str, max_age: int | None) -> None:
    response.set_cookie(
        SESSION_COOKIE_NAME,
        token,
        max_age=max_age,
        httponly=True,
        samesite="lax",
        secure=False,
        path="/",
    )


def _clear_session_cookie(response: Response) -> None:
    response.delete_cookie(SESSION_COOKIE_NAME, path="/", samesite="lax")


def get_optional_user(
    session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
) -> AuthUser | None:
    return auth_store.get_user_by_token(session_token)


def require_user(user: AuthUser | None = Depends(get_optional_user)) -> AuthUser:
    if user is None:
        raise HTTPException(status_code=401, detail="请先登录。")
    return user


@asynccontextmanager
async def lifespan(app: FastAPI):
    global fallback_llm, last_error, pipeline, startup_error

    logger.info("app_startup_begin")
    expired = auth_store.cleanup_expired_sessions()
    logger.info("auth_store_ready | db=%s | expired_sessions_removed=%s", AUTH_DB, expired)
    logger.info("cv_service_ready | health=%s", cv_service.health())

    fallback_llm = OllamaChatClient()
    ok, error = fallback_llm.health()
    logger.info("ollama_health_on_startup | ok=%s | error=%s", ok, error)

    try:
        pipeline = MedicalRAGPipeline()
        if AUTO_INGEST_ON_STARTUP:
            logger.info("startup_auto_ingest_enabled")
            await asyncio.to_thread(pipeline.ingest_docs, False)
        else:
            logger.info("startup_auto_ingest_skipped | reason=MEDICAL_RAG_AUTO_INGEST not enabled")
        startup_error = ""
        logger.info("app_startup_rag_ready")
    except Exception as exc:
        startup_error = str(exc)
        last_error = startup_error
        pipeline = None
        logger.exception("app_startup_rag_failed | fallback_enabled=%s | error=%s", fallback_llm is not None, exc)

    yield
    logger.info("app_shutdown")


app = FastAPI(title="Local Medical RAG + CV Portal", version="1.1.0", lifespan=lifespan)


@app.get("/")
async def root(user: AuthUser | None = Depends(get_optional_user)):
    target = "/app" if user else "/login"
    return RedirectResponse(target, status_code=303)


@app.get("/login", response_class=HTMLResponse)
async def login_page(user: AuthUser | None = Depends(get_optional_user)):
    if user:
        return RedirectResponse("/app", status_code=303)
    return _html_file(LOGIN_HTML, "static/login.html")


@app.get("/app", response_class=HTMLResponse)
async def app_page(user: AuthUser | None = Depends(get_optional_user)):
    if user is None:
        return RedirectResponse("/login", status_code=303)
    logger.debug("app_page | username=%s", user.username)
    return _html_file(INDEX_HTML, "static/index.html")


@app.post("/api/auth/register", response_model=AuthResponse)
async def register(req: AuthRequest, response: Response):
    try:
        result = auth_store.register(req.username, req.password, req.auto_login)
    except AuthError as exc:
        logger.warning("auth_register_failed | username=%s | reason=%s", req.username[:64], exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _set_session_cookie(response, result.session_token, result.max_age)
    logger.info(
        "auth_register_success | user_id=%s | username=%s | auto_login=%s",
        result.user.id,
        result.user.username,
        req.auto_login,
    )
    return AuthResponse(username=result.user.username)


@app.post("/api/auth/login", response_model=AuthResponse)
async def login(req: AuthRequest, response: Response):
    try:
        result = auth_store.login(req.username, req.password, req.auto_login)
    except AuthError as exc:
        logger.warning("auth_login_failed | username=%s | reason=%s", req.username[:64], exc)
        raise HTTPException(status_code=401, detail=str(exc)) from exc

    _set_session_cookie(response, result.session_token, result.max_age)
    logger.info(
        "auth_login_success | user_id=%s | username=%s | auto_login=%s",
        result.user.id,
        result.user.username,
        req.auto_login,
    )
    return AuthResponse(username=result.user.username)


@app.post("/api/auth/logout")
async def logout(
    response: Response,
    user: AuthUser = Depends(require_user),
    session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
):
    auth_store.logout(session_token)
    _clear_session_cookie(response)
    logger.info("auth_logout | user_id=%s | username=%s", user.id, user.username)
    return {"ok": True}


@app.get("/api/auth/me", response_model=AuthResponse)
async def me(user: AuthUser = Depends(require_user)):
    return AuthResponse(username=user.username)


@app.get("/health")
async def health():
    fallback_ok = False
    fallback_error = "fallback llm not initialized"
    if fallback_llm is not None:
        fallback_ok, fallback_error = fallback_llm.health()

    base = {
        "fallback_available": fallback_ok,
        "fallback_error": fallback_error,
        "startup_error": startup_error,
        "last_error": last_error,
        "log_file": str(LOG_FILE),
        "auto_ingest_on_startup": AUTO_INGEST_ON_STARTUP,
        "cv": cv_service.health(),
    }

    if pipeline is None:
        return {
            "ready": False,
            "rag_ready": False,
            **base,
        }

    return {
        "ready": True,
        "rag_ready": True,
        **base,
        **pipeline.health(),
    }


def _direct_answer_without_rag(question: str, reason: str) -> ChatResponse:
    global last_error

    if fallback_llm is None:
        last_error = "fallback llm not initialized"
        logger.error("fallback_unavailable | reason=%s", last_error)
        raise HTTPException(status_code=503, detail="Ollama 保底模型未初始化，无法回答。")

    try:
        logger.warning("api_direct_fallback_start | reason=%s | question=%s", reason, question[:120])
        answer = fallback_llm.chat(build_direct_messages(question, reason))
        safety_notice = build_safety_notice(question)
        logger.info("api_direct_fallback_complete | answer_chars=%s", len(answer))
        return ChatResponse(
            answer=answer,
            sources=[],
            safety_notice=safety_notice,
            used_context=False,
            answer_mode="direct_fallback",
            fallback_reason=reason,
        )
    except Exception as exc:
        last_error = str(exc)
        logger.exception("api_direct_fallback_failed | error=%s", exc)
        raise HTTPException(status_code=503, detail=f"Ollama 保底回答失败：{exc}") from exc


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, user: AuthUser = Depends(require_user)):
    global last_error

    question = req.question.strip()
    logger.info("api_chat_request | username=%s | question=%s", user.username, question[:120])
    if pipeline is None:
        reason = f"RAG 服务未就绪：{startup_error or 'unknown startup error'}"
        return await asyncio.to_thread(_direct_answer_without_rag, question, reason)

    try:
        bundle = await asyncio.to_thread(pipeline.answer, question)
    except Exception as exc:
        last_error = str(exc)
        logger.exception("api_chat_pipeline_failed | error=%s", exc)
        return await asyncio.to_thread(_direct_answer_without_rag, question, f"RAG 问答链路失败：{exc}")

    return ChatResponse(
        answer=bundle.answer,
        sources=bundle.sources,
        safety_notice=bundle.safety_notice,
        used_context=bundle.used_context,
        answer_mode=bundle.answer_mode,
        fallback_reason=bundle.fallback_reason,
    )


@app.get("/api/cv/health")
async def cv_health(user: AuthUser = Depends(require_user)):
    logger.debug("cv_health_requested | username=%s", user.username)
    return cv_service.health()


@app.post("/api/cv/detect-image")
async def detect_image(
    request: Request,
    conf: float = Query(default=0.5, ge=0.01, le=0.99),
    iou: float = Query(default=0.45, ge=0.01, le=0.99),
    user: AuthUser = Depends(require_user),
):
    content_type = request.headers.get("content-type", "")
    if content_type and not content_type.lower().startswith("image/"):
        raise HTTPException(status_code=400, detail="请上传 JPG、PNG 或 BMP 图片。")

    image_bytes = await request.body()
    logger.info("cv_detect_request | username=%s | bytes=%s | conf=%s | iou=%s", user.username, len(image_bytes), conf, iou)
    try:
        return await asyncio.to_thread(cv_service.detect_image, image_bytes, conf, iou)
    except ValueError as exc:
        logger.warning("cv_detect_bad_request | username=%s | error=%s", user.username, exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        logger.error("cv_detect_model_missing | username=%s | error=%s", user.username, exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("cv_detect_failed | username=%s | error=%s", user.username, exc)
        raise HTTPException(status_code=503, detail=f"病灶识别失败：{exc}") from exc


@app.post("/admin/reindex", response_model=ReindexResponse)
async def reindex(rebuild: bool = False, user: AuthUser = Depends(require_user)):
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail=f"RAG 服务未就绪，无法重建索引：{startup_error or 'unknown startup error'}",
        )
    logger.info("admin_reindex_requested | username=%s | rebuild=%s", user.username, rebuild)
    stats = await asyncio.to_thread(pipeline.ingest_docs, rebuild)
    return ReindexResponse(stats=stats)


@app.get("/admin/logs", response_class=PlainTextResponse)
async def logs(lines: int = 200, user: AuthUser = Depends(require_user)):
    logger.info("admin_logs_requested | username=%s | lines=%s", user.username, lines)
    return PlainTextResponse(read_recent_logs(lines), media_type="text/plain; charset=utf-8")


if __name__ == "__main__":
    try:
        import uvicorn
    except Exception as exc:
        raise SystemExit("缺少 uvicorn，请先执行：pip install -r requirements.txt") from exc

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
