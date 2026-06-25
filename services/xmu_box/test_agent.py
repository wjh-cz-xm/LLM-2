"""
XMU Box Agent 适配层 — 测试脚本
================================
测试提示词注入、响应解析、消息转换的正确性。
可通过 --live 参数进行真实 API 调用测试。
"""
import io
import json
import os
import sys

# UTF-8 编码
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent_adapter import (
    is_agent_capable,
    build_system_prompt_suffix,
    inject_tool_prompt,
    convert_messages_for_xmu,
    parse_response,
    format_openai_response,
    format_streaming_tool_calls,
    format_streaming_content,
    tools_to_description,
)

PASS = "✅"
FAIL = "❌"


# ── 测试用例 ──────────────────────────────────────────

def test_is_agent_capable():
    """测试白名单检查"""
    print("── test_is_agent_capable ──")
    assert is_agent_capable("moonshotGpt128K"), "Kimi 应在白名单"
    assert is_agent_capable("qwen"), "Qwen 应在白名单"
    assert not is_agent_capable("deepseekR1_saas"), "DeepSeek 不在白名单"
    assert not is_agent_capable("360GPT64k"), "360 不在白名单"
    print(f"{PASS} 白名单检查正确\n")


def test_tools_to_description():
    """测试工具描述生成"""
    print("── test_tools_to_description ──")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "读取文件内容",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "文件路径"}
                    },
                    "required": ["path"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "search_web",
                "description": "搜索网页",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "搜索关键词"},
                        "num": {"type": "integer", "description": "结果数量"}
                    },
                    "required": ["query"]
                }
            }
        }
    ]
    desc = tools_to_description(tools)
    print(desc)
    assert "read_file" in desc
    assert "search_web" in desc
    assert "读取文件内容" in desc
    assert "path (string) [必填]" in desc
    assert "num (integer)" in desc
    print(f"{PASS} 工具描述生成正确\n")


def test_build_system_prompt_suffix():
    """测试提示词后缀生成"""
    print("── test_build_system_prompt_suffix ──")
    tools = [{"type": "function", "function": {"name": "test_tool", "description": "测试工具"}}]
    suffix = build_system_prompt_suffix(tools, "qwen")
    assert "<tool_call>" in suffix
    assert "test_tool" in suffix
    assert "</tool_call>" in suffix
    print(f"{PASS} 提示词后缀生成正确\n")


def test_inject_tool_prompt():
    """测试提示词注入"""
    print("── test_inject_tool_prompt ──")

    tools = [{"type": "function", "function": {"name": "test", "description": "test"}}]

    # 情况 1: 有 system 消息 → 追加
    msgs1 = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
    ]
    result1 = inject_tool_prompt(msgs1, tools, "qwen")
    assert len(result1) == 2
    assert result1[0]["role"] == "system"
    assert "You are helpful." in result1[0]["content"]
    assert "<tool_call>" in result1[0]["content"]
    print(f"  {PASS} 有 system 消息 → 正确追加")

    # 情况 2: 无 system 消息 → 插入
    msgs2 = [
        {"role": "user", "content": "Hello"},
    ]
    result2 = inject_tool_prompt(msgs2, tools, "qwen")
    assert len(result2) == 2
    assert result2[0]["role"] == "system"
    assert "<tool_call>" in result2[0]["content"]
    print(f"  {PASS} 无 system 消息 → 正确插入")

    # 情况 3: 原列表不被修改
    msgs3 = [{"role": "user", "content": "Hello"}]
    _ = inject_tool_prompt(msgs3, tools, "qwen")
    assert len(msgs3) == 1
    assert "Hello" == msgs3[0]["content"]
    print(f"  {PASS} 原消息列表不被修改\n")


def test_convert_messages_for_xmu():
    """测试消息转换"""
    print("── test_convert_messages_for_xmu ──")

    # 情况 1: 普通消息不变
    msgs1 = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]
    result1 = convert_messages_for_xmu(msgs1)
    assert len(result1) == 3
    assert result1[0]["content"] == "You are helpful."
    assert result1[1]["content"] == "Hello"
    assert result1[2]["content"] == "Hi there!"
    print(f"  {PASS} 普通消息保持不变")

    # 情况 2: assistant 带 tool_calls → 转 XML
    msgs2 = [
        {"role": "user", "content": "读取 app.py"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "read_file", "arguments": '{"path": "app.py"}'}}
        ]},
        {"role": "tool", "content": "print('hello')", "tool_call_id": "call_1"},
    ]
    result2 = convert_messages_for_xmu(msgs2)
    assert len(result2) == 3
    # assistant → 文本 <tool_call>
    assert "<tool_call>" in result2[1]["content"]
    assert "read_file" in result2[1]["content"]
    assert result2[1]["role"] == "assistant"
    # tool → user 消息
    assert result2[2]["role"] == "user"
    assert "[Tool Result" in result2[2]["content"]
    assert "print('hello')" in result2[2]["content"]
    print(f"  {PASS} tool_calls → XML 转换正确")

    # 情况 3: 空消息列表
    result3 = convert_messages_for_xmu([])
    assert result3 == []
    print(f"  {PASS} 空消息列表处理正确\n")


def test_parse_response():
    """测试响应解析"""
    print("── test_parse_response ──")

    # 情况 1: 纯工具调用
    text1 = '<tool_call>\n{"name": "read_file", "arguments": {"path": "app.py"}}\n</tool_call>'
    r1 = parse_response(text1)
    assert len(r1["tool_calls"]) == 1
    assert r1["tool_calls"][0]["function"]["name"] == "read_file"
    assert "app.py" in r1["tool_calls"][0]["function"]["arguments"]
    assert r1["content"] == ""
    print(f"  {PASS} 纯工具调用 → 正确解析")

    # 情况 2: 思考 + 工具调用
    text2 = """<thinking>
用户想要读取文件，我需要使用 read_file 工具。
</thinking>

<tool_call>
{"name": "read_file", "arguments": {"path": "app.py"}}
</tool_call>"""
    r2 = parse_response(text2)
    assert len(r2["tool_calls"]) == 1
    assert "用户想要读取文件" in r2["thinking"]
    assert r2["content"] == ""
    print(f"  {PASS} 思考 + 工具调用 → 正确分离")

    # 情况 3: 思考 + 普通回复（无工具调用）
    text3 = """<thinking>
这是一个简单的问题，无需工具。
</thinking>

您好！厦门大学是一所位于福建省厦门市的高等学府。"""
    r3 = parse_response(text3)
    assert len(r3["tool_calls"]) == 0
    assert "简单的问题" in r3["thinking"]
    assert "厦门大学" in r3["content"]
    print(f"  {PASS} 思考 + 普通回复 → 正确分离")

    # 情况 4: 纯普通回复
    text4 = "您好！请问有什么可以帮助您的？"
    r4 = parse_response(text4)
    assert len(r4["tool_calls"]) == 0
    assert r4["thinking"] == ""
    assert "帮助" in r4["content"]
    print(f"  {PASS} 纯普通回复 → 正确")

    # 情况 5: 空输入
    r5 = parse_response("")
    assert r5["content"] == ""
    assert len(r5["tool_calls"]) == 0
    print(f"  {PASS} 空输入 → 正确")

    # 情况 6: 无标签包裹的纯 JSON 工具调用
    text6 = '{"name": "read_file", "arguments": {"path": "config.py"}}'
    r6 = parse_response(text6)
    assert len(r6["tool_calls"]) == 1
    assert r6["tool_calls"][0]["function"]["name"] == "read_file"
    print(f"  {PASS} 无标签纯 JSON → 正确回退解析")

    # 情况 7: arguments 为 JSON string
    text7 = '<tool_call>\n{"name": "run_code", "arguments": {"code": "print(1)"}}\n</tool_call>'
    r7 = parse_response(text7)
    assert len(r7["tool_calls"]) == 1
    assert r7["tool_calls"][0]["function"]["name"] == "run_code"
    args = r7["tool_calls"][0]["function"]["arguments"]
    assert "print(1)" in args
    print(f"  {PASS} arguments 正确保留\n")


def test_format_openai_response():
    """测试 OpenAI 响应格式"""
    print("── test_format_openai_response ──")

    # 情况 1: 普通响应
    r1 = format_openai_response(content="Hello!", model="qwen")
    assert r1["choices"][0]["message"]["content"] == "Hello!"
    assert r1["choices"][0]["finish_reason"] == "stop"
    assert "tool_calls" not in r1["choices"][0]["message"]
    print(f"  {PASS} 普通响应格式正确")

    # 情况 2: 工具调用响应
    tool_calls = [{
        "id": "call_abc123",
        "type": "function",
        "function": {
            "name": "read_file",
            "arguments": '{"path": "app.py"}'
        }
    }]
    r2 = format_openai_response(
        content="", model="qwen",
        tool_calls=tool_calls
    )
    assert r2["choices"][0]["finish_reason"] == "tool_calls"
    assert r2["choices"][0]["message"]["tool_calls"] == tool_calls
    assert r2["choices"][0]["message"]["content"] is None
    print(f"  {PASS} 工具调用响应格式正确")

    # 情况 3: 带 reasoning_content
    r3 = format_openai_response(
        content="Answer", model="qwen",
        reasoning_content="Let me think..."
    )
    assert r3["choices"][0]["message"]["reasoning_content"] == "Let me think..."
    print(f"  {PASS} reasoning_content 正确包含\n")


def test_format_streaming_tool_calls():
    """测试流式工具调用输出"""
    print("── test_format_streaming_tool_calls ──")
    tool_calls = [{
        "id": "call_xyz",
        "type": "function",
        "function": {
            "name": "read_file",
            "arguments": '{"path": "app.py"}'
        }
    }]
    chunks = format_streaming_tool_calls(tool_calls, "qwen")
    assert len(chunks) >= 3  # id/name chunk + arguments chunk + finish + [DONE]

    # 检查第一个 chunk 有 function name
    d1 = json.loads(chunks[0][6:].strip())  # strip "data: " prefix
    tc = d1["choices"][0]["delta"].get("tool_calls", [])
    assert len(tc) == 1
    assert tc[0]["function"]["name"] == "read_file"

    # 检查有 finish_reason = "tool_calls"
    found_finish = False
    for chunk in chunks:
        if "tool_calls" in chunk:
            data = json.loads(chunk[6:].strip())
            if data["choices"][0].get("finish_reason") == "tool_calls":
                found_finish = True
    assert found_finish
    print(f"  {PASS} 流式 tool_calls chunk 格式正确\n")


def test_format_streaming_content():
    """测试流式内容输出"""
    print("── test_format_streaming_content ──")
    chunks = format_streaming_content("Hello World", "Thinking...", "qwen")
    assert len(chunks) >= 2  # reasoning + content chunks + finish + [DONE]

    # 检查有 reasoning_content
    found_reasoning = False
    found_done = False
    for chunk in chunks:
        if chunk.startswith("data: [DONE]"):
            found_done = True
        elif "reasoning_content" in chunk:
            found_reasoning = True
    assert found_reasoning
    assert found_done
    print(f"  {PASS} 流式内容 chunk 格式正确\n")


# ── 真实 API 测试 ─────────────────────────────────────

def test_live_chat(model: str = "qwen", tools: list = None):
    """真实 API 调用测试（需要代理在运行）"""
    import requests

    proxy_url = "http://127.0.0.1:8801/v1/chat/completions"

    messages = [{"role": "user", "content": "读取 /tmp/test.py 文件的内容"}]

    body = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    if tools:
        body["tools"] = tools

    print(f"  发送请求到 {proxy_url} ...")
    try:
        resp = requests.post(proxy_url, json=body, timeout=120)
        print(f"  HTTP {resp.status_code}")

        if resp.status_code == 200:
            data = resp.json()
            choice = data["choices"][0]
            msg = choice["message"]
            finish = choice["finish_reason"]

            print(f"  finish_reason: {finish}")
            if msg.get("tool_calls"):
                print(f"  tool_calls: {json.dumps(msg['tool_calls'], ensure_ascii=False, indent=2)}")
            if msg.get("reasoning_content"):
                print(f"  reasoning: {msg['reasoning_content'][:200]}...")
            if msg.get("content"):
                print(f"  content: {msg['content'][:300]}")
            return True
        else:
            print(f"  错误: {resp.text[:500]}")
            return False
    except requests.ConnectionError:
        print(f"  {FAIL} 无法连接代理 (是否已启动?)")
        return False


# ── 主入口 ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="XMU Box Agent 适配层测试")
    parser.add_argument("--live", action="store_true", help="进行真实 API 调用测试")
    parser.add_argument("--model", default="qwen", help="测试模型 (qwen / kimi)")
    args = parser.parse_args()

    print("=" * 60)
    print("XMU Box Agent 适配层 — 单元测试")
    print("=" * 60)
    print()

    # 运行所有单元测试
    test_is_agent_capable()
    test_tools_to_description()
    test_build_system_prompt_suffix()
    test_inject_tool_prompt()
    test_convert_messages_for_xmu()
    test_parse_response()
    test_format_openai_response()
    test_format_streaming_tool_calls()
    test_format_streaming_content()

    print("=" * 60)
    print(f"{PASS} 所有单元测试通过！")
    print("=" * 60)

    # 真实 API 测试
    if args.live:
        print()
        print("=" * 60)
        print(f"真实 API 测试 — 模型: {args.model}")
        print("=" * 60)

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "读取指定路径的文件内容。参数：path (string, 必填) 文件路径。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "要读取的文件路径"
                            }
                        },
                        "required": ["path"]
                    }
                }
            }
        ]

        print("\n── 测试 1: 带 tools 的请求 ──")
        ok1 = test_live_chat(args.model, tools=tools)

        print("\n── 测试 2: 无 tools 的请求（对比）──")
        ok2 = test_live_chat(args.model, tools=None)

        if ok1 and ok2:
            print(f"\n{PASS} 真实 API 测试全部通过")
        else:
            print(f"\n{FAIL} 部分测试失败")
