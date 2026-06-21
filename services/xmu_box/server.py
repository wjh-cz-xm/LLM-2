"""
XMU Box AI -> OpenAI 兼容代理服务器 (FastAPI)
============================================
将厦门大学 box.xmu.edu.cn 平台 15+ 免费模型封装为 OpenAI 兼容 API。
LiteLLM 通过 api_base 指向本服务即可调用。

凭证从环境变量读取（XMU_USERNAME / XMU_PASSWORD），不硬编码。
"""
import os
import sys
import io
import json
import time
import uuid
import argparse
import logging
from typing import Optional
from contextlib import asynccontextmanager

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from xmu_box_api import XmuBoxAI

# ── 全局状态 ──────────────────────────────────────────
_ai: Optional[XmuBoxAI] = None
_last_login = 0
LOGIN_TTL = 3600  # 1 小时重新登录

# 模型 ID 映射：OpenAI 兼容名 -> XMU Box 内部名
MODEL_MAP = {
    "360GPT": "360GPT",
    "360": "360GPT",
    "deepseek": "deepseek",
    "deepseek-v4": "deepseek",
    "deepseekv3": "deepseekv3",
    "deepseek-v3": "deepseekv3",
    "qwen": "qwen",
    "tongyi": "qwen",
    "moonshot": "moonshotK2",
    "kimi": "moonshotK2",
    "kimi-k2": "moonshotK2",
    "glm": "glm4.7",
    "zhipu": "glm4.7",
    "minimax": "abab",
    "doubao": "Doubao",
    "wenxin": "WenXin4",
    "hunyuan": "Hunyuan",
    "spark": "SparkDesk",
    "sensechat": "SenseChat",
    "baichuan": "Baichuan",
    "yi": "yi",
    "mathgpt": "MathGPT",
    # SaaS 模型（支持联网搜索+深度思考）
    "xmu-r1": "deepseekR1_saas",
    "xmu-r1-search": "deepseekR1_saas",
}

SAAS_MODELS = {"deepseekR1_saas", "xmu-r1", "xmu-r1-search"}

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("xmu-proxy")


# ── Pydantic Models ────────────────────────────────────
class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "360GPT"
    messages: list[Message]
    stream: bool = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    # XMU 特有参数
    search: bool = False
    deep_thinking: bool = False


# ── 辅助 ──────────────────────────────────────────────
def ensure_login():
    global _last_login
    if not _ai:
        raise HTTPException(500, "XMU Box 未初始化")
    if time.time() - _last_login > LOGIN_TTL:
        if _ai._verify_session():
            _last_login = time.time()
            return
        print("重新登录...")
        if _ai.login():
            _last_login = time.time()
        else:
            raise HTTPException(500, "XMU Box 登录失败")


def resolve_model(name: str) -> tuple[str, bool]:
    """返回 (内部模型ID, 是否SaaS模型)"""
    internal = MODEL_MAP.get(name, name)
    is_saas = internal in SAAS_MODELS
    return internal, is_saas


def format_openai_chunk(content: str, model: str, finish: bool = False) -> str:
    delta = {} if finish else {"content": content}
    chunk = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": "stop" if finish else None,
        }],
    }
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"


def format_openai_response(content: str, model: str) -> dict:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": len(content),
            "total_tokens": len(content),
        },
    }


# ── App ───────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _ai, _last_login
    username = os.environ.get("XMU_USERNAME", "")
    password = os.environ.get("XMU_PASSWORD", "")
    if not username or not password:
        raise RuntimeError("缺少 XMU_USERNAME / XMU_PASSWORD 环境变量")
    print("登录 XMU Box...", flush=True)
    _ai = XmuBoxAI(username, password)
    if _ai.login():
        _last_login = time.time()
        print("登录成功，服务已就绪", flush=True)
    else:
        raise RuntimeError("XMU Box login failed")
    yield
    print("服务关闭", flush=True)


app = FastAPI(title="XMU Box AI Proxy", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/v1/models")
async def list_models():
    """列出可用模型"""
    ensure_login()
    models = _ai.list_models()
    result = [
        {"id": m["type"], "object": "model", "created": 0, "owned_by": "xmu-box"}
        for m in models
    ]
    # 加上 SaaS 模型
    result.append({"id": "deepseekR1_saas", "object": "model", "created": 0, "owned_by": "xmu-box"})
    # 加上别名
    for alias, target in MODEL_MAP.items():
        if alias != target:
            result.append({"id": alias, "object": "model", "created": 0, "owned_by": "xmu-box"})
    return {"object": "list", "data": result}


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest):
    """聊天补全（OpenAI 兼容）"""
    ensure_login()

    model, is_saas = resolve_model(req.model)
    messages = [m.model_dump() for m in req.messages]

    # 提取最后一条用户消息
    user_msg = ""
    for m in reversed(messages):
        if m["role"] == "user":
            user_msg = m["content"]
            break
    if not user_msg:
        raise HTTPException(400, "缺少用户消息")

    history = messages[:-1] if len(messages) > 1 else None

    if is_saas:
        # SaaS API（支持搜索+深度思考）
        if req.stream:
            def generate_saas():
                for text, meta in _ai.search_chat_stream(
                    user_msg,
                    search=req.search,
                    deep_thinking=req.deep_thinking or False,
                    history=history,
                ):
                    yield format_openai_chunk(text, model)
                yield format_openai_chunk("", model, finish=True)
                yield "data: [DONE]\n\n"

            return StreamingResponse(generate_saas(), media_type="text/event-stream")

        result = _ai.search_chat(
            user_msg, search=req.search,
            deep_thinking=req.deep_thinking, history=history,
        )
        if result is None:
            raise HTTPException(500, "AI 返回为空")
        return JSONResponse(format_openai_response(result, model))

    # 旧版 aiapi（15 模型）
    _ai.set_model(model)
    if req.stream:
        def generate_old():
            for chunk in _ai.chat_stream(user_msg):
                yield format_openai_chunk(chunk, model)
            yield format_openai_chunk("", model, finish=True)
            yield "data: [DONE]\n\n"

        return StreamingResponse(generate_old(), media_type="text/event-stream")

    result = _ai.chat(user_msg)
    if result is None:
        raise HTTPException(500, "AI 返回为空")
    return JSONResponse(format_openai_response(result, model))


@app.get("/health")
async def health():
    return {"status": "ok"}


# ── 入口 ───────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="XMU Box AI Proxy")
    parser.add_argument("--port", type=int, default=8801)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    print(f"XMU Box AI Proxy -> http://{args.host}:{args.port}")
    print(f"  OpenAI Base URL: http://{args.host}:{args.port}/v1")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
