"""
晓懂 (XiaoDong) -> OpenAI 兼容 API 服务器 (FastAPI)
==================================================
将厦门大学 TronClass 晓懂 AI 助手封装为 /v1/chat/completions。
支持流式、ReAct 工具调用、多轮对话上下文。

凭证从环境变量读取（XMU_USERNAME / XMU_PASSWORD / XMU_COURSE_ID）。
"""
import os
import re
import sys
import io
import json
import time
import uuid
import argparse
import threading
from typing import Optional
from contextlib import asynccontextmanager

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from xiaodong_api import XiaoDongAPI
from tronclass_api import create_session


# ── 常量 ──────────────────────────────────────────────────────────
DEFAULT_PORT = 8800
DEFAULT_COURSE_ID = 88250

MODELS = {
    "xiaodong": {
        "id": "xiaodong",
        "object": "model",
        "created": 1717200000,
        "owned_by": "xmu-tronclass",
    },
    "xiaodong-think": {
        "id": "xiaodong-think",
        "object": "model",
        "created": 1717200000,
        "owned_by": "xmu-tronclass",
    },
}
MODEL_LIST = {"object": "list", "data": list(MODELS.values())}


# ── 全局状态 ──────────────────────────────────────────────────────
_xd_api: Optional[XiaoDongAPI] = None
_init_lock = threading.Lock()


def get_api() -> XiaoDongAPI:
    """懒初始化晓懂 API（线程安全）"""
    global _xd_api
    if _xd_api is not None:
        return _xd_api
    with _init_lock:
        if _xd_api is not None:
            return _xd_api

        username = os.environ.get("XMU_USERNAME", "")
        course_id = int(os.environ.get("XMU_COURSE_ID", str(DEFAULT_COURSE_ID)))

        print("[init] 登录 TronClass ...")
        # create_session 优先用 Cookie 缓存，password 不会被实际使用
        session = create_session(username, os.environ.get("XMU_PASSWORD", ""))
        if not session:
            print("[init] 登录失败！请检查:")
            print("       1. xmu_rollcall 的 Cookie 是否有效")
            print("       2. 或设置环境变量 XMU_USERNAME / XMU_PASSWORD")
            raise RuntimeError("TronClass 登录失败")

        print(f"[init] 初始化晓懂 (course={course_id}) ...")
        _xd_api = XiaoDongAPI(session, course_id)
        token = _xd_api._get_bearer_token()
        print(f"[init] Token: {token[:30]}... OK")
        return _xd_api


# ── ReAct 工具调用提示词 ──────────────────────────────────────────
TOOL_SYSTEM_PROMPT = """
You have access to the following tools. When you need information beyond your knowledge, use a tool by outputting a tool call block in your response.

<available_tools>
{tools_json}
</available_tools>

**How to call a tool:**
Output the tool call in this exact format within your response:
<tool_call>
{{"name": "tool_name", "arguments": {{"arg1": "value1"}}}}
</tool_call>

After you receive the tool result, continue your response using that information.
Do NOT make up information if a tool can provide it. Call the tool first.

**Rules:**
- Output exactly ONE <tool_call> block per response if you need a tool.
- Put the tool call at the END of your response, after any reasoning text.
- If you don't need a tool, just respond normally (no <tool_call> block).
- The tool result will be provided in the next message with role="tool".
"""

TOOL_CALL_RE = re.compile(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', re.DOTALL)


# ── OpenAI 格式转换 ───────────────────────────────────────────────
def openai_to_xiaodong(messages: list, model: str = "xiaodong",
                       tools: list = None) -> dict:
    """将 OpenAI messages 格式转换为晓懂 API 参数。
    支持 ReAct 工具调用：如果有 tools，注入工具提示词。"""
    system_parts = []
    user_messages = []
    has_tool_results = False

    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")

        if role == "system":
            system_parts.append(content)

        elif role == "user":
            if system_parts and not user_messages:
                prefix = "\n\n".join(system_parts)
                content = f"[系统指令]\n{prefix}\n\n[用户问题]\n{content}"
                system_parts.clear()
            user_messages.append(content)

        elif role == "assistant":
            tc = msg.get("tool_calls")
            if tc:
                calls_text = []
                for t in tc:
                    fn = t.get("function", {})
                    calls_text.append(
                        f"<tool_call>\n"
                        f'{{"name": "{fn.get("name", "")}", '
                        f'"arguments": {json.dumps(fn.get("arguments", {}), ensure_ascii=False)}'
                        f"}}\n</tool_call>"
                    )
                if content:
                    user_messages.append(f"[助手推理]\n{content}\n\n[工具调用]\n" + "\n".join(calls_text))
                else:
                    user_messages.append("[工具调用]\n" + "\n".join(calls_text))
            elif content:
                pass  # 普通助手回复，服务端已保存

        elif role == "tool":
            has_tool_results = True
            tool_name = msg.get("name", msg.get("tool_call_id", "tool"))
            result = content
            if user_messages:
                user_messages[-1] += (
                    f"\n\n[工具返回: {tool_name}]\n{result}\n\n"
                    f"请基于以上工具返回的信息，用中文回答用户的问题。"
                )
            else:
                user_messages.append(
                    f"[工具返回: {tool_name}]\n{result}\n\n"
                    f"请基于以上工具返回的信息回答。"
                )

    if tools and not has_tool_results:
        tools_json = json.dumps([
            {"name": t.get("function", {}).get("name", ""),
             "description": t.get("function", {}).get("description", ""),
             "parameters": t.get("function", {}).get("parameters", {})}
            for t in tools
        ], ensure_ascii=False, indent=2)
        tool_prompt = TOOL_SYSTEM_PROMPT.format(tools_json=tools_json)
        if user_messages:
            user_messages[0] = tool_prompt + "\n\n" + user_messages[0]
        else:
            user_messages.append(tool_prompt)

    query = user_messages[-1] if user_messages else "Hello"

    inputs = {}
    if "think" in model.lower():
        inputs["deep_thinking"] = True

    return {"query": query, "inputs": inputs}


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    """从响应文本中解析工具调用。返回 (纯净文本, tool_calls列表)。"""
    matches = TOOL_CALL_RE.findall(text)
    if not matches:
        return text, []

    tool_calls = []
    for match_str in matches:
        try:
            parsed = json.loads(match_str)
            fn_name = parsed.get("name", "")
            fn_args = parsed.get("arguments", {})
            tool_calls.append({
                "id": f"call_{uuid.uuid4().hex[:8]}",
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": json.dumps(fn_args, ensure_ascii=False),
                },
            })
        except json.JSONDecodeError:
            continue

    clean_text = TOOL_CALL_RE.sub("", text).strip()
    return clean_text, tool_calls


def _gen_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def build_openai_response(full_text: str, model: str, msg_id: str = "",
                          tool_calls: list = None) -> dict:
    """构建 OpenAI 非流式响应，支持 tool_calls"""
    message = {"role": "assistant", "content": full_text or None}
    if tool_calls:
        message["tool_calls"] = tool_calls
        if not full_text:
            message.pop("content")

    return {
        "id": msg_id or _gen_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": "tool_calls" if tool_calls else "stop",
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


class StreamAccumulator:
    """流式响应累加器，缓冲到 message_end 后解析 tool_calls 再统一发送"""

    def __init__(self, model: str):
        self.model = model
        self.buffer = ""
        self.msg_id = _gen_id()

    def feed(self, event) -> list[str]:
        chunks = []

        if event.type == "message":
            self.buffer += event.answer
            return []  # 缓冲，等 message_end

        elif event.type == "message_end":
            clean_text, tool_calls = parse_tool_calls(self.buffer)

            if tool_calls:
                if clean_text:
                    chunks.append("data: " + json.dumps({
                        "id": self.msg_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": self.model,
                        "choices": [{"index": 0, "delta": {"content": clean_text}, "finish_reason": None}],
                    }, ensure_ascii=False) + "\n\n")
                chunks.append("data: " + json.dumps({
                    "id": self.msg_id,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": self.model,
                    "choices": [{"index": 0, "delta": {"tool_calls": [
                        {"index": 0, "id": tc["id"], "type": "function",
                         "function": {"name": tc["function"]["name"],
                                      "arguments": tc["function"]["arguments"]}}
                        for tc in tool_calls
                    ]}, "finish_reason": None}],
                }, ensure_ascii=False) + "\n\n")
                chunks.append("data: " + json.dumps({
                    "id": self.msg_id, "object": "chat.completion.chunk",
                    "created": int(time.time()), "model": self.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                }, ensure_ascii=False) + "\n\n")
            else:
                if self.buffer:
                    chunks.append("data: " + json.dumps({
                        "id": self.msg_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": self.model,
                        "choices": [{"index": 0, "delta": {"content": self.buffer}, "finish_reason": None}],
                    }, ensure_ascii=False) + "\n\n")
                chunks.append("data: " + json.dumps({
                    "id": self.msg_id, "object": "chat.completion.chunk",
                    "created": int(time.time()), "model": self.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                }, ensure_ascii=False) + "\n\n")

            chunks.append("data: [DONE]\n\n")

        return chunks


# ── 对话管理（内存）──────────────────────────────────────────────
class ConversationStore:
    """OpenAI 不传 conversation_id，用 X-Conversation-Id header 维持多轮上下文。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._store: dict[str, str] = {}

    def get(self, conv_id: str) -> str:
        with self._lock:
            return self._store.get(conv_id, "")

    def set(self, conv_id: str, xd_conv_id: str):
        with self._lock:
            self._store[conv_id] = xd_conv_id

    def clear(self, conv_id: str):
        with self._lock:
            self._store.pop(conv_id, None)


conv_store = ConversationStore()


# ── App ───────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    get_api()
    yield


app = FastAPI(title="XiaoDong Proxy", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Message(BaseModel):
    role: str
    content: str = ""


class ChatRequest(BaseModel):
    model: str = "xiaodong"
    messages: list[Message]
    stream: bool = False
    tools: Optional[list] = None


@app.get("/v1/models")
async def list_models():
    return MODEL_LIST


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest, request: Request):
    """聊天补全（OpenAI 兼容，支持流式与工具调用）"""
    api = get_api()

    model = req.model or "xiaodong"
    messages = [m.model_dump() for m in req.messages]
    tools = req.tools

    client_conv_id = request.headers.get("X-Conversation-Id", "")
    xd_conv_id = conv_store.get(client_conv_id) if client_conv_id else ""

    xd_params = openai_to_xiaodong(messages, model, tools=tools)

    if req.stream:
        def generate():
            accumulator = StreamAccumulator(model)
            try:
                for event in api.chat(
                    query=xd_params["query"],
                    conversation_id=xd_conv_id,
                    inputs=xd_params["inputs"],
                ):
                    for chunk in accumulator.feed(event):
                        yield chunk
                    if event.type == "message_end" and event.conversation_id:
                        if client_conv_id:
                            conv_store.set(client_conv_id, event.conversation_id)
            except Exception as e:
                yield f'data: {json.dumps({"error": str(e)}, ensure_ascii=False)}\n\n'
                yield "data: [DONE]\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # 非流式
    try:
        full_text, meta = api.chat_sync(
            query=xd_params["query"],
            conversation_id=xd_conv_id,
            inputs=xd_params["inputs"],
        )
        conv_id = meta.get("conversation_id", "")
        if conv_id and client_conv_id:
            conv_store.set(client_conv_id, conv_id)

        clean_text, tool_calls = parse_tool_calls(full_text)
        resp = build_openai_response(
            clean_text, model,
            meta.get("message_id", ""),
            tool_calls=tool_calls if tool_calls else None,
        )
        return JSONResponse(resp)
    except Exception as e:
        raise HTTPException(500, str(e))


# ── 入口 ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="晓懂 OpenAI 兼容 API 服务器")
    parser.add_argument("--port", "-p", type=int, default=DEFAULT_PORT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--course", "-c", type=int, default=DEFAULT_COURSE_ID,
                        help="课程 ID")
    args = parser.parse_args()

    if args.course != DEFAULT_COURSE_ID:
        os.environ["XMU_COURSE_ID"] = str(args.course)

    print("=" * 56)
    print("  晓懂 OpenAI 兼容 API 服务器")
    print("=" * 56)
    get_api()
    print(f"\n[OK] http://{args.host}:{args.port}")
    print(f"  POST /v1/chat/completions  (stream + tools)")
    print(f"  GET  /v1/models")
    print(f"  GET  /health")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
