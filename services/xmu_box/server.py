"""
XMU Box AI -> OpenAI 兼容代理服务器 (FastAPI)
============================================
将厦门大学 box.xmu.edu.cn 平台 15+ 免费模型封装为 OpenAI 兼容 API。
LiteLLM 通过 api_base 指向本服务即可调用。

v1.1 — 新增 Agent 适配层：通过提示词注入实现 Tool Calling + Thinking，
       使 XMU Box 模型可用于 Codex/OpenClaw 等 Agent 框架。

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
from typing import Optional, Any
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
from agent_adapter import (
    is_agent_capable,
    has_native_thinking,
    inject_tool_prompt,
    convert_messages_for_xmu,
    parse_response,
    format_openai_response as agent_format_response,
    format_streaming_tool_calls,
    format_streaming_content,
)
from context_manager import (
    truncate_messages,
    ContextStats,
)

# ── 全局状态 ──────────────────────────────────────────
_ai: Optional[XmuBoxAI] = None
_last_login = 0
LOGIN_TTL = 3600  # 1 小时重新登录

# 模型 ID 映射：OpenAI 兼容名 -> XMU Box 内部名
MODEL_MAP = {
    # ── SaaS 新模型名 (bizType=ai_search, 2026-06 实测) ──
    "360GPT": "360GPT64k",          "360": "360GPT64k",
    "360GPT64k": "360GPT64k",
    "deepseek": "deepseekR1_saas",   "deepseek-v4": "deepseekR1_saas",
    "deepseekR1_saas": "deepseekR1_saas",  # 服务端标注=DeepSeek-V4
    "deepseekv3": "deepseekv3",      "deepseek-v3": "deepseekv3",
    "qwen": "qwen",                  "tongyi": "qwen",
    "moonshot": "moonshotGpt128K",   "kimi": "moonshotGpt128K",
    "kimi-k2": "moonshotGpt128K",    "moonshotK2": "moonshotGpt128K",
    "moonshotGpt128K": "moonshotGpt128K",
    "glm": "glm128",                 "zhipu": "glm128",
    "glm4.7": "glm128",              "glm128": "glm128",
    "minimax": "abab",               "abab": "abab",
    "doubao": "Doubao256K",          "Doubao": "Doubao256K",
    "Doubao256K": "Doubao256K",
    "wenxin": "WenXin4128",          "WenXin4": "WenXin4128",
    "WenXin4128": "WenXin4128",
    "hunyuan": "Hunyuan256K",        "Hunyuan": "Hunyuan256K",
    "Hunyuan256K": "Hunyuan256K",
    # ── 已下线模型（仅旧 aiapi，无 SaaS 新名）──
    "spark": "SparkDesk",            "SparkDesk": "SparkDesk",
    "sensechat": "SenseChat",        "SenseChat": "SenseChat",
    "baichuan": "Baichuan",          "Baichuan": "Baichuan",
    "yi": "yi",                      "mathgpt": "MathGPT",
    "MathGPT": "MathGPT",
}

# SaaS 端点支持的 10 个 gptType（bizType=ai_search 返回）
SAAS_MODELS = {"360GPT64k", "deepseekR1_saas", "deepseekv3", "qwen",
               "moonshotGpt128K", "glm128", "abab", "Doubao256K",
               "Hunyuan256K", "WenXin4128"}

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("xmu-proxy")


# ── Pydantic Models ────────────────────────────────────
class ToolFunction(BaseModel):
    name: str
    description: str = ""
    parameters: dict = {}


class Tool(BaseModel):
    type: str = "function"
    function: ToolFunction


class FunctionCall(BaseModel):
    name: str = ""
    arguments: str = ""


class ToolCall(BaseModel):
    id: str = ""
    type: str = "function"
    function: FunctionCall = FunctionCall()
    index: int = 0


class Message(BaseModel):
    role: str
    content: Any = None
    tool_calls: Optional[list[ToolCall]] = None
    tool_call_id: Optional[str] = None


class ChatRequest(BaseModel):
    model: str = "360GPT"
    messages: list[Message]
    stream: bool = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    # XMU 特有参数
    search: bool = False
    deep_thinking: bool = False
    # OpenAI 标准 Function Calling
    tools: Optional[list[Tool]] = None
    tool_choice: Any = None  # "auto" | "none" | "required" | {"type": "function", "function": {"name": "x"}}


# ── 辅助 ──────────────────────────────────────────────
def ensure_login():
    global _last_login
    if not _ai:
        raise HTTPException(500, "XMU Box 未初始化")
    if time.time() - _last_login > LOGIN_TTL:
        if _ai._verify_session():
            _last_login = time.time()
            return
        log.info("重新登录...")
        if _ai.login():
            _last_login = time.time()
        else:
            raise HTTPException(500, "XMU Box 登录失败")


def resolve_model(name: str) -> tuple[str, bool]:
    """返回 (内部模型ID, 是否SaaS模型)"""
    internal = MODEL_MAP.get(name, name)
    is_saas = internal in SAAS_MODELS
    return internal, is_saas


def _should_use_agent_path(model_internal: str, tools: Optional[list]) -> bool:
    """判断是否走 Agent 适配路径"""
    if not tools:
        return False
    return is_agent_capable(model_internal)


def _normalize_tools(tools: Optional[list[Tool]]) -> list[dict]:
    """将 Pydantic Tool 列表转为普通 dict 列表"""
    if not tools:
        return []
    result = []
    for t in tools:
        if isinstance(t, dict):
            result.append(t)
        else:
            result.append(t.model_dump())
    return result


def _normalize_messages(messages: list[Message]) -> list[dict]:
    """将 Pydantic Message 列表转为普通 dict 列表"""
    result = []
    for m in messages:
        d = {"role": m.role, "content": m.content}
        if m.tool_calls:
            d["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                }
                for tc in m.tool_calls
            ]
        if m.tool_call_id:
            d["tool_call_id"] = m.tool_call_id
        result.append(d)
    return result


def _extract_tool_choice_name(tool_choice: Any) -> Optional[str]:
    """从 tool_choice 中提取指定的工具名（如有）"""
    if isinstance(tool_choice, dict):
        func = tool_choice.get("function", {})
        return func.get("name")
    return None


def format_openai_chunk(content: str, model: str, finish: bool = False,
                        reasoning_content: str = "") -> str:
    """基础流式 chunk（无 tool_calls）"""
    delta = {}
    if not finish:
        if content:
            delta["content"] = content
        if reasoning_content:
            delta["reasoning_content"] = reasoning_content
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


def format_openai_response(content: str, model: str,
                           reasoning_content: str = "") -> dict:
    """基础非流式响应（无 tool_calls）"""
    message = {"role": "assistant", "content": content}
    if reasoning_content:
        message["reasoning_content"] = reasoning_content
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": len(content) + len(reasoning_content),
            "total_tokens": len(content) + len(reasoning_content),
        },
    }


# ── Agent 适配路径逻辑 ────────────────────────────────

def _prepare_agent_messages(messages: list[dict], tools: list[dict],
                            model_internal: str, tool_choice: Any) -> list[dict]:
    """准备发送给 XMU Box 的消息（注入提示词 + 转换格式）"""
    # 1. 转换 OpenAI tool/messages 格式 → XMU 文本格式
    xmu_messages = convert_messages_for_xmu(messages)

    # 2. 注入工具调用提示词
    xmu_messages = inject_tool_prompt(xmu_messages, tools, model_internal)

    # 3. 如果 tool_choice 指定了特定工具，追加强调指令
    forced_tool = _extract_tool_choice_name(tool_choice)
    if forced_tool:
        xmu_messages.append({
            "role": "system",
            "content": f"IMPORTANT: You MUST use the tool '{forced_tool}' to answer this request."
        })
    elif tool_choice == "required":
        xmu_messages.append({
            "role": "system",
            "content": "IMPORTANT: You MUST use one of the available tools. Do NOT answer directly."
        })

    return xmu_messages


# ── App ───────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _ai, _last_login
    username = os.environ.get("XMU_USERNAME", "")
    password = os.environ.get("XMU_PASSWORD", "")
    if not username or not password:
        raise RuntimeError("缺少 XMU_USERNAME / XMU_PASSWORD 环境变量")
    log.info("登录 XMU Box...")
    _ai = XmuBoxAI(username, password)
    if _ai.login():
        _last_login = time.time()
        log.info("登录成功，服务已就绪")
    else:
        raise RuntimeError("XMU Box login failed")
    yield
    log.info("服务关闭")


app = FastAPI(title="XMU Box AI Proxy", version="1.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/v1/models")
async def list_models():
    """列出可用模型（bizType=ai_search 优先，fallback 旧端点）"""
    ensure_login()
    models = _ai.list_all_models() if hasattr(_ai, 'list_all_models') else _ai.list_models()
    seen = set()
    result = []
    for m in models:
        mtype = m.get('type', m.get('name', ''))
        if mtype and mtype not in seen:
            seen.add(mtype)
            result.append({"id": mtype, "object": "model", "created": 0, "owned_by": "xmu-box"})
    for alias, target in MODEL_MAP.items():
        if alias != target and alias not in seen:
            seen.add(alias)
            result.append({"id": alias, "object": "model", "created": 0, "owned_by": "xmu-box"})
    return {"object": "list", "data": result}


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest):
    """聊天补全（OpenAI 兼容）- v1.1 支持 Tool Calling

    两条路径:
      - Agent 路径: 有 tools + 模型在白名单 → 提示词注入 + 响应解析
      - 原生路径: 无 tools 或模型不在白名单 → 原有逻辑（向下兼容）
    """
    ensure_login()

    model, is_saas = resolve_model(req.model)
    messages_raw = _normalize_messages(req.messages)
    tools_raw = _normalize_tools(req.tools)

    use_agent = _should_use_agent_path(model, tools_raw)

    if use_agent:
        log.info(f"[agent] {req.model} tools={len(tools_raw)} stream={req.stream}")
    else:
        log.info(f"[native] {req.model} tools={len(tools_raw)} stream={req.stream}")

    # ═══════════════════════════════════════════════════════
    # Agent 适配路径：提示词注入 + 响应解析
    # ═══════════════════════════════════════════════════════
    if use_agent:
        # ── 1. 准备消息（注入工具提示词 + 转换格式）──
        agent_messages = _prepare_agent_messages(
            messages_raw, tools_raw, model, req.tool_choice
        )

        # ── 2. 上下文截断 ──
        agent_messages, ctx_stats = truncate_messages(agent_messages, model)
        if ctx_stats.was_truncated:
            log.warning(
                f"[agent] {req.model}: CONTEXT TRUNCATED "
                f"({ctx_stats.messages_original}→{ctx_stats.messages_kept} msgs, "
                f"{ctx_stats.tokens_used}/{ctx_stats.tokens_limit} tokens)"
            )

        # ── 3. 提取最后一条用户消息作为 question ──
        user_msg = ""
        for m in reversed(agent_messages):
            if m["role"] == "user":
                user_msg = m["content"]
                break

        if not user_msg:
            raise HTTPException(400, "缺少用户消息")

        history = agent_messages[:-1] if len(agent_messages) > 1 else None

        # 调用上游（非流式收集完整响应，确保准确解析）
        # 原生思维链模型自动启用 deep_thinking，直接从上游获取 reasoning_content
        use_deep_thinking = req.deep_thinking or has_native_thinking(model)
        result = _ai.search_chat(
            user_msg,
            gpt_type=model,
            search=req.search,
            deep_thinking=use_deep_thinking,
            history=history,
        )

        if result is None:
            raise HTTPException(500, "AI 返回为空")

        full_text, reasoning = result

        # 解析响应
        parsed = parse_response(full_text)

        # 如果 native reasoning 有内容，优先使用；否则用 parsed 中的
        final_reasoning = reasoning or parsed["thinking"]
        final_content = parsed["content"]
        final_tool_calls = parsed["tool_calls"]

        log.info(f"[agent] parsed: content={len(final_content)}chars, "
                 f"reasoning={len(final_reasoning)}chars, "
                 f"tool_calls={len(final_tool_calls)}")

        # ── 流式输出 ──
        if req.stream:
            def generate_agent_stream():
                # 首条 SSE 注入上下文统计（供客户端解析）
                yield f"data: {json.dumps({'x_context': ctx_stats.to_dict()}, ensure_ascii=False)}\n\n"
                if final_tool_calls:
                    # 先输出思考内容（如有）
                    if final_reasoning:
                        yield format_openai_chunk(
                            "", model, reasoning_content=final_reasoning
                        )
                    # 输出 tool_calls chunks
                    for chunk in format_streaming_tool_calls(final_tool_calls, model):
                        yield chunk
                else:
                    # 模拟流式输出文本内容
                    for chunk in format_streaming_content(
                        final_content, final_reasoning, model
                    ):
                        yield chunk

            return StreamingResponse(
                generate_agent_stream(),
                media_type="text/event-stream",
                headers=ctx_stats.to_headers(),
            )

        # ── 非流式输出 ──
        resp = agent_format_response(
            content=final_content,
            model=model,
            reasoning_content=final_reasoning,
            tool_calls=final_tool_calls if final_tool_calls else None,
        )
        return JSONResponse(resp, headers=ctx_stats.to_headers())

    # ═══════════════════════════════════════════════════════
    # 原生路径：原有逻辑（向下兼容）
    # ═══════════════════════════════════════════════════════
    if not is_saas:
        # 非 SaaS 旧模型 → 继续走旧版 aiapi（不支持 tools）
        _ai.set_model(model)

    # ── 上下文截断（原生路径）──
    native_messages, ctx_stats = truncate_messages(messages_raw, model)
    if ctx_stats.was_truncated:
        log.warning(
            f"[native] {req.model}: CONTEXT TRUNCATED "
            f"({ctx_stats.messages_original}→{ctx_stats.messages_kept} msgs, "
            f"{ctx_stats.tokens_used}/{ctx_stats.tokens_limit} tokens)"
        )

    # 提取最后一条用户消息
    user_msg = ""
    for m in reversed(native_messages):
        if m["role"] == "user":
            user_msg = m["content"]
            break
    if not user_msg:
        raise HTTPException(400, "缺少用户消息")

    history = native_messages[:-1] if len(native_messages) > 1 else None

    if is_saas:
        # ── SaaS 路径（10 个新模型）──
        if req.stream:
            def generate_saas():
                for text, reasoning, meta in _ai.search_chat_stream(
                    user_msg,
                    gpt_type=model,
                    search=req.search,
                    deep_thinking=req.deep_thinking or False,
                    history=history,
                ):
                    yield format_openai_chunk(text, model,
                                             reasoning_content=reasoning)
                yield format_openai_chunk("", model, finish=True)
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                generate_saas(), media_type="text/event-stream",
                headers=ctx_stats.to_headers(),
            )

        result = _ai.search_chat(
            user_msg, gpt_type=model,
            search=req.search, deep_thinking=req.deep_thinking,
            history=history,
        )
        if result is None:
            raise HTTPException(500, "AI 返回为空")
        content, reasoning = result
        return JSONResponse(
            format_openai_response(content, model, reasoning_content=reasoning),
            headers=ctx_stats.to_headers(),
        )

    # ── 旧版 aiapi fallback ──
    if req.stream:
        def generate_old():
            for chunk in _ai.chat_stream(user_msg):
                yield format_openai_chunk(chunk, model)
            yield format_openai_chunk("", model, finish=True)
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            generate_old(), media_type="text/event-stream",
            headers=ctx_stats.to_headers(),
        )

    result = _ai.chat(user_msg)
    if result is None:
        raise HTTPException(500, "AI 返回为空")
    return JSONResponse(
        format_openai_response(result, model),
        headers=ctx_stats.to_headers(),
    )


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
