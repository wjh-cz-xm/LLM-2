"""
XMU Box Agent 适配层 — 通过提示词注入实现工具调用与思维链
============================================================
将「用户提问→模型回答」的简单问答 API 升级为支持 Function Calling
和 Thinking 的 OpenAI 兼容接口，使 Codex/OpenClaw 等 Agent 框架可用。

核心机制:
  1. 提示词注入 — 在 system 消息中注入工具定义 + 输出格式指令 (<tool_call> XML 标签)
  2. 响应解析 — 从模型文本输出中提取 <tool_call>/<thinking> 标签
  3. 会话转换 — 将 OpenAI tool role 消息转为文本描述喂给上游

仅对白名单模型启用 (AGENT_CAPABLE_MODELS)，其他模型走原有路径。
"""

import re
import json
import uuid
import time
import logging
from typing import Optional, Any

log = logging.getLogger("xmu-agent-adapter")

# ── 白名单：提示词注入仅对这些模型生效 ──────────────────
AGENT_CAPABLE_MODELS = {
    "moonshotGpt128K",  # Kimi K2
    "qwen",             # Qwen (通义千问)
    "abab",             # MiniMax — 原生思维链 + 工具调用
    "deepseekR1_saas",  # DeepSeek-V4 — 校企版无原生思考，走提示词注入
    "deepseekv3",       # DeepSeek-V3.2 — 同上
}

# ── 原生思维链模型：上游 deep_thinking=true 返回 reasoning_content ──
# 这些模型不需要提示词注入 <thinking> 标签，直接从上游取 reasoning_content
NATIVE_THINKING_MODELS = {
    "abab",             # MiniMax — 强制思考，上游返回 reasoning_content
    "360GPT64k",        # 360GPT — 强制思考，上游返回 reasoning_content
}


def has_native_thinking(model_id: str) -> bool:
    """检查模型是否支持原生 deep_thinking (上游返回 reasoning_content)"""
    return model_id in NATIVE_THINKING_MODELS

# ── 提示词模板 ─────────────────────────────────────────

SYSTEM_PROMPT_SUFFIX_EN = """
## Tool Calling Protocol

You have access to external tools. When you need to use a tool, you MUST respond with ONLY a tool call block:

<tool_call>
{{"name": "<tool_name>", "arguments": <arguments_json>}}
</tool_call>

CRITICAL RULES:
1. Output ONLY the <tool_call> block, NOTHING else (no text before or after)
2. The JSON inside <tool_call> must be VALID JSON
3. "arguments" must be a JSON object (not a string)
4. Call only ONE tool at a time
5. After receiving the tool result, continue with your response or call another tool

## Thinking (Optional)

You may include reasoning before tool calls or final answer:

<thinking>
step-by-step reasoning...
</thinking>

## Available Tools

{tools_json}
"""

SYSTEM_PROMPT_SUFFIX_CN = """
## 工具调用协议

你可以使用外部工具来完成任务。当你需要使用工具时，必须只输出一个工具调用块：

<tool_call>
{{"name": "<工具名称>", "arguments": <参数JSON对象>}}
</tool_call>

关键规则：
1. 只输出 <tool_call> 块，不要输出任何其他文字
2. <tool_call> 内部的 JSON 必须合法
3. "arguments" 必须是 JSON 对象（不是字符串）
4. 每次只能调用一个工具
5. 收到工具结果后，继续回答或调用其他工具

## 思考（可选）

你可以在工具调用或最终回答前输出思考过程：

<thinking>
逐步推理...
</thinking>

## 可用工具

{tools_json}
"""

# 工具专用模板（无 <thinking> 指令 — 用于原生思维链模型）
# 原生思维链模型的 reasoning 从上游 deep_thinking=true 获取，不需要模型自己输出 <thinking>
SYSTEM_PROMPT_SUFFIX_CN_TOOL_ONLY = """
## 工具调用协议

你可以使用外部工具来完成任务。当你需要使用工具时，必须只输出一个工具调用块：

<tool_call>
{{"name": "<工具名称>", "arguments": <参数JSON对象>}}
</tool_call>

关键规则：
1. 只输出 <tool_call> 块，不要输出任何其他文字
2. <tool_call> 内部的 JSON 必须合法
3. "arguments" 必须是 JSON 对象（不是字符串）
4. 每次只能调用一个工具
5. 收到工具结果后，继续回答或调用其他工具

## 可用工具

{tools_json}
"""

# 模型专属模板微调
PROMPT_TEMPLATES = {
    "moonshotGpt128K": {
        "suffix": SYSTEM_PROMPT_SUFFIX_CN,
        "native_thinking": False,
    },
    "qwen": {
        "suffix": SYSTEM_PROMPT_SUFFIX_CN,
        "native_thinking": False,
    },
    "abab": {
        "suffix": SYSTEM_PROMPT_SUFFIX_CN_TOOL_ONLY,  # 原生思维链，不注入 <thinking> 指令
        "native_thinking": True,
    },
    "deepseekR1_saas": {
        "suffix": SYSTEM_PROMPT_SUFFIX_CN,  # 校企版无原生思考，走提示词注入
        "native_thinking": False,
    },
    "deepseekv3": {
        "suffix": SYSTEM_PROMPT_SUFFIX_CN,  # 同上
        "native_thinking": False,
    },
}


def is_agent_capable(model_id: str) -> bool:
    """检查模型是否在白名单中"""
    return model_id in AGENT_CAPABLE_MODELS


# ── 提示词构建 ────────────────────────────────────────

def tools_to_description(tools: list) -> str:
    """将 OpenAI tools 格式转为人类可读的描述文本"""
    lines = []
    for i, tool in enumerate(tools):
        func = tool.get("function", tool)
        name = func.get("name", f"tool_{i}")
        desc = func.get("description", "")
        params = func.get("parameters", {})

        lines.append(f"### {name}")
        lines.append(f"描述: {desc}")

        if params:
            props = params.get("properties", {})
            required = params.get("required", [])
            if props:
                lines.append("参数:")
                for pname, pinfo in props.items():
                    req_mark = " [必填]" if pname in required else ""
                    ptype = pinfo.get("type", "string")
                    pdesc = pinfo.get("description", "")
                    lines.append(f"  - {pname} ({ptype}){req_mark}: {pdesc}")
        lines.append("")

    return "\n".join(lines)


def build_system_prompt_suffix(tools: list, model: str = "") -> str:
    """构建工具调用的系统提示词后缀

    将 tools 定义注入到提示词中，指导模型使用 <tool_call> 标签输出工具调用。
    """
    model_config = PROMPT_TEMPLATES.get(model, PROMPT_TEMPLATES.get("qwen", {}))
    template = model_config.get("suffix", SYSTEM_PROMPT_SUFFIX_CN)

    tools_json = json.dumps(tools, ensure_ascii=False, indent=2)
    return template.format(tools_json=tools_json)


def inject_tool_prompt(messages: list, tools: list, model: str = "") -> list:
    """注入工具调用提示词到消息列表

    在有 system 消息时追加到末尾；无 system 消息时插入到最前面。
    返回新的消息列表（不修改原列表）。
    """
    msgs = [dict(m) for m in messages]  # 浅拷贝

    suffix = build_system_prompt_suffix(tools, model)

    # 找到 system 消息并追加
    for m in msgs:
        if m.get("role") == "system":
            content = m.get("content", "")
            if isinstance(content, str):
                m["content"] = content + "\n\n" + suffix
            else:
                # content 可能是 list（多模态），转换为 str
                m["content"] = str(content) + "\n\n" + suffix
            return msgs

    # 没有 system 消息 → 插入到最前面
    msgs.insert(0, {"role": "system", "content": suffix})
    return msgs


# ── 会话历史转换 ──────────────────────────────────────

def _tool_call_to_xml(tool_call: dict) -> str:
    """将 OpenAI tool_call 转为 XML 文本"""
    func = tool_call.get("function", {})
    name = func.get("name", "")
    args_str = func.get("arguments", "{}")
    # arguments 可能是 JSON 字符串或已解析的 dict
    if isinstance(args_str, str):
        try:
            args_obj = json.loads(args_str)
        except json.JSONDecodeError:
            args_obj = args_str
    else:
        args_obj = args_str

    inner = json.dumps({"name": name, "arguments": args_obj}, ensure_ascii=False)
    return f"<tool_call>\n{inner}\n</tool_call>"


def convert_messages_for_xmu(messages: list) -> list:
    """将 OpenAI 格式消息列表转换为 XMU Box 可接受的格式

    转换规则:
      - assistant 消息中的 tool_calls → 转为 <tool_call> XML 文本
      - tool 角色消息 → 转为 user 消息，内容为 "[Tool Result: <name>]\n<content>"
      - 其他消息保持不变
    """
    converted = []

    for m in messages:
        role = m.get("role", "")
        content = m.get("content", "")
        tool_calls = m.get("tool_calls")

        if role == "assistant" and tool_calls:
            # assistant 带 tool_calls → 转成文本 <tool_call>
            text_parts = []
            if content:
                text_parts.append(content)
            for tc in tool_calls:
                text_parts.append(_tool_call_to_xml(tc))
            converted.append({"role": "assistant", "content": "\n\n".join(text_parts)})

        elif role == "tool":
            # tool 角色 → user 消息，标注工具结果
            tool_name = m.get("tool_call_id", "unknown")
            # 尝试从上一个 assistant 消息获取工具名
            tool_content = content if content else "(empty result)"
            converted.append({
                "role": "user",
                "content": f"[Tool Result: {tool_name}]\n{tool_content}"
            })

        else:
            # system / user / 普通 assistant → 保持不变
            converted.append({"role": role, "content": str(content) if content else ""})

    return converted


# ── 响应解析 ──────────────────────────────────────────

# 尝试匹配多种可能的 tool_call 格式
TOOL_CALL_PATTERNS = [
    # 标准格式: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
    re.compile(r'<tool_call>\s*(.*?)\s*</tool_call>', re.DOTALL),
    # 备用: ```json 代码块
    re.compile(r'```json\s*\n?\s*(\{[^`]*"name"\s*:\s*"[^"]+"[^`]*\})\s*\n?\s*```', re.DOTALL),
    # 备用: 直接 JSON 带 name 和 arguments (整个匹配即为 JSON)
    re.compile(r'(\{[^{}]*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{[^{}]*\}[^{}]*\})', re.DOTALL),
]

THINKING_PATTERN = re.compile(r'<thinking>(.*?)</thinking>', re.DOTALL)


def _try_parse_json(text: str) -> Optional[dict]:
    """尝试解析 JSON，支持多种容错"""
    # 直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 尝试修复常见错误：多行参数、尾部逗号等
    cleaned = text.strip()
    # 移除尾部逗号
    cleaned = re.sub(r',\s*}', '}', cleaned)
    cleaned = re.sub(r',\s*]', ']', cleaned)
    # 处理多行字符串中的换行
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    return None


def parse_response(text: str) -> dict:
    """解析模型输出，提取 tool_calls / thinking / content

    Args:
        text: 模型原始输出文本

    Returns:
        {
            "thinking": str,        # 思考内容 (可为空)
            "content": str,         # 普通文本内容 (可为空)
            "tool_calls": [         # 工具调用列表
                {
                    "id": "call_xxx",
                    "type": "function",
                    "function": {
                        "name": "...",
                        "arguments": "{...}"
                    }
                }
            ]
        }
    """
    if not text or not text.strip():
        return {"thinking": "", "content": "", "tool_calls": []}

    result = {"thinking": "", "content": "", "tool_calls": []}
    remaining = text

    # 1. 提取 <thinking>...</thinking>
    thinking_match = THINKING_PATTERN.search(remaining)
    if thinking_match:
        result["thinking"] = thinking_match.group(1).strip()
        remaining = THINKING_PATTERN.sub('', remaining, count=1)

    # 2. 提取 <tool_call>...</tool_call>
    for pattern in TOOL_CALL_PATTERNS:
        tool_match = pattern.search(remaining)
        if tool_match:
            # 优先取 group(1)，否则取整个匹配
            try:
                json_str = tool_match.group(1).strip()
            except IndexError:
                json_str = tool_match.group(0).strip()
            parsed = _try_parse_json(json_str)
            if parsed and "name" in parsed:
                name = parsed["name"]
                arguments = parsed.get("arguments", {})

                # arguments 可能是 dict 或 str，统一转为 JSON string
                if isinstance(arguments, dict):
                    arguments = json.dumps(arguments, ensure_ascii=False)
                elif not isinstance(arguments, str):
                    arguments = str(arguments)

                result["tool_calls"].append({
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {
                        "name": str(name),
                        "arguments": arguments,
                    }
                })
                # 移除 tool_call 块
                remaining = pattern.sub('', remaining, count=1)
                break

    # 3. 剩余文本作为 content
    # 清理空白和残留标签
    remaining = re.sub(r'<\s*/?\s*(tool_call|thinking)\s*>', '', remaining, flags=re.IGNORECASE)
    result["content"] = remaining.strip()

    # 4. 如果没有提取到 tool_calls，再尝试全文 JSON 匹配
    if not result["tool_calls"] and not result["content"].strip():
        # 可能整个回复就是一个 JSON 工具调用（无标签包裹）
        parsed = _try_parse_json(text.strip())
        if parsed and "name" in parsed and "arguments" in parsed:
            arguments = parsed.get("arguments", {})
            if isinstance(arguments, dict):
                arguments = json.dumps(arguments, ensure_ascii=False)
            result["tool_calls"].append({
                "id": f"call_{uuid.uuid4().hex[:8]}",
                "type": "function",
                "function": {
                    "name": parsed["name"],
                    "arguments": arguments,
                }
            })
            result["content"] = ""

    return result


# ── OpenAI 格式输出 ───────────────────────────────────

def make_chunk_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:12]}"


def format_openai_chunk(content: str = "", model: str = "",
                        reasoning_content: str = "",
                        tool_calls: list = None,
                        finish_reason: str = None) -> str:
    """构建流式 SSE chunk (OpenAI 兼容)

    Args:
        content: 文本内容
        model: 模型名
        reasoning_content: 思考内容
        tool_calls: 工具调用列表 (每个元素含 index, id, function.name, function.arguments)
        finish_reason: "stop" / "tool_calls" / None
    """
    delta = {}
    if content:
        delta["content"] = content
    if reasoning_content:
        delta["reasoning_content"] = reasoning_content
    if tool_calls:
        delta["tool_calls"] = tool_calls

    chunk = {
        "id": make_chunk_id(),
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    }
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"


def format_openai_response(content: str = "", model: str = "",
                           reasoning_content: str = "",
                           tool_calls: list = None) -> dict:
    """构建非流式响应 (OpenAI 兼容)"""
    message = {}
    if content:
        message["content"] = content
    if reasoning_content:
        message["reasoning_content"] = reasoning_content
    if tool_calls:
        message["tool_calls"] = tool_calls
        message["content"] = None  # OpenAI 规范：tool_calls 时 content 为 null

    if not message:
        message["content"] = ""

    message["role"] = "assistant"

    # 计算 token 数（估算）
    total_chars = len(content or "") + len(reasoning_content or "") + len(json.dumps(tool_calls or [], ensure_ascii=False))

    return {
        "id": make_chunk_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": "tool_calls" if tool_calls else "stop",
        }],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": max(total_chars // 4, 1),
            "total_tokens": max(total_chars // 4, 1),
        },
    }


def format_streaming_tool_calls(tool_calls: list, model: str) -> list:
    """将工具调用转换为流式 chunk 序列

    模拟 OpenAI 流式 tool_calls 输出:
      1. 第一个 chunk: delta.tool_calls = [{index, id, type, function: {name, arguments: ""}}]
      2. 后续 chunks: delta.tool_calls = [{index, function: {arguments: "..."}}]
      3. 最后: finish_reason = "tool_calls"

    Returns:
        list of SSE strings
    """
    if not tool_calls:
        return []

    chunks = []

    for i, tc in enumerate(tool_calls):
        func_name = tc["function"]["name"]
        func_args = tc["function"]["arguments"]

        # Chunk 1: 声明 tool_call（含 id 和 name）
        chunks.append(format_openai_chunk(
            content="",
            model=model,
            tool_calls=[{
                "index": i,
                "id": tc["id"],
                "type": "function",
                "function": {"name": func_name, "arguments": ""},
            }],
            finish_reason=None,
        ))

        # Chunk 2: 传递 arguments
        chunks.append(format_openai_chunk(
            content="",
            model=model,
            tool_calls=[{
                "index": i,
                "function": {"arguments": func_args},
            }],
            finish_reason=None,
        ))

    # 结束
    chunks.append(format_openai_chunk(
        content="", model=model, finish_reason="tool_calls"
    ))
    chunks.append("data: [DONE]\n\n")

    return chunks


def format_streaming_content(content: str, reasoning: str, model: str) -> list:
    """将文本内容转为流式 chunk 序列（模拟流式输出）

    先输出 reasoning_content，再输出 content，最后 finish。
    为兼容 Agent 框架，逐字符输出内容以模拟真实流式。
    """
    chunks = []

    # 1. 输出 reasoning_content（思考过程）
    if reasoning:
        chunks.append(format_openai_chunk(
            content="", model=model,
            reasoning_content=reasoning,
        ))

    # 2. 逐字符输出 content（模拟流式）
    if content:
        # 分组输出，每组若干字符，减少 chunk 数量
        chunk_size = 4
        for i in range(0, len(content), chunk_size):
            piece = content[i:i + chunk_size]
            chunks.append(format_openai_chunk(content=piece, model=model))

    # 3. 结束
    chunks.append(format_openai_chunk(content="", model=model, finish_reason="stop"))
    chunks.append("data: [DONE]\n\n")

    return chunks
