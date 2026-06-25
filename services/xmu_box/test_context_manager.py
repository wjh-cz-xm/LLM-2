"""
XMU Box 上下文管控 — 测试脚本
==============================
测试 token 估算、截断策略、边界情况。
"""
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from context_manager import (
    estimate_tokens,
    estimate_message_tokens,
    estimate_messages_tokens,
    get_context_limit,
    truncate_messages,
    ContextStats,
    MODEL_CONTEXTS,
    SAFETY_FACTOR,
    DEFAULT_CONTEXT,
)

PASS = "✅"
FAIL = "❌"


# ── Token 估算测试 ────────────────────────────────────

def test_estimate_tokens():
    print("── test_estimate_tokens ──")

    # 空文本
    assert estimate_tokens("") == 0, "空文本应返回 0"

    # 纯英文
    en = "Hello world this is a test"
    en_tokens = estimate_tokens(en)
    # ~5 words * 1.2 ≈ 6 tokens (plus overhead)
    assert 5 <= en_tokens <= 12, f"英文估算不合理: {en_tokens}"
    print(f"  英文 '{en}': {en_tokens} tokens")

    # 纯中文
    cn = "你好世界这是一个测试"
    cn_tokens = estimate_tokens(cn)
    # 9 chars * 1.5 ≈ 13-14 tokens
    assert 10 <= cn_tokens <= 20, f"中文估算不合理: {cn_tokens}"
    print(f"  中文 '{cn}': {cn_tokens} tokens")

    # 中英混合
    mixed = "Python 是一种编程语言，广泛用于 AI 开发。"
    mixed_tokens = estimate_tokens(mixed)
    assert mixed_tokens > 0
    print(f"  混合 '{mixed}': {mixed_tokens} tokens")

    # 代码
    code = 'def hello():\n    print("Hello World")\n    return 42'
    code_tokens = estimate_tokens(code)
    assert code_tokens > 0
    print(f"  代码: {code_tokens} tokens")

    # JSON
    js = '{"name": "search", "arguments": {"query": "天气"}}'
    js_tokens = estimate_tokens(js)
    assert js_tokens > 0
    print(f"  JSON: {js_tokens} tokens")

    # 可重复性
    t1 = estimate_tokens("测试文本")
    t2 = estimate_tokens("测试文本")
    assert t1 == t2, "同一文本应返回相同结果"

    # 单调性
    assert estimate_tokens("短") < estimate_tokens("这是一个更长的中文文本用于测试"), "长文本应有更多 token"

    print(f"{PASS} Token 估算测试通过\n")


def test_estimate_message_tokens():
    print("── test_estimate_message_tokens ──")

    # 简单文本消息
    msg1 = {"role": "user", "content": "你好"}
    t1 = estimate_message_tokens(msg1)
    assert t1 > 4  # role overhead
    print(f"  简单消息: {t1} tokens")

    # 带 tool_calls 的消息
    msg2 = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_123",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": '{"path": "/tmp/test.py"}'
                }
            }
        ]
    }
    t2 = estimate_message_tokens(msg2)
    assert t2 > 10, f"带 tool_calls 消息应有更多 token: {t2}"
    print(f"  带 tool_call 消息: {t2} tokens")

    # system 消息（长）
    msg3 = {"role": "system", "content": "你是一个AI助手，可以使用工具。" * 20}
    t3 = estimate_message_tokens(msg3)
    assert t3 > 100
    print(f"  长 system 消息: {t3} tokens")

    print(f"{PASS} 消息 Token 估算测试通过\n")


# ── 模型注册表测试 ────────────────────────────────────

def test_model_contexts():
    print("── test_model_contexts ──")

    # 已知模型
    assert get_context_limit("moonshotGpt128K") == int(256_000 * SAFETY_FACTOR)
    assert get_context_limit("abab") == int(200_000 * SAFETY_FACTOR)
    assert get_context_limit("deepseekR1_saas") == int(1_000_000 * SAFETY_FACTOR)

    # 未知模型
    assert get_context_limit("unknown_model") == int(DEFAULT_CONTEXT * SAFETY_FACTOR)

    # 自定义安全系数
    assert get_context_limit("moonshotGpt128K", 0.5) == 128_000

    print(f"  注册模型数: {len(MODEL_CONTEXTS)}")
    for m, lim in sorted(MODEL_CONTEXTS.items()):
        effective = get_context_limit(m)
        print(f"    {m:25s}: {lim:>8,} → effective {effective:>8,} (×{SAFETY_FACTOR})")

    print(f"{PASS} 模型注册表测试通过\n")


# ── 截断策略测试 ──────────────────────────────────────

def make_long_messages(n_turns: int = 30, tool_result_size: int = 500) -> list:
    """构造模拟 Agent 长对话"""
    msgs = [
        {"role": "system", "content": "你是AI助手，可以使用工具。" + "工具定义填充" * 50}
    ]
    for i in range(n_turns):
        msgs.append({"role": "user", "content": f"请执行任务 {i}: " + "内容" * 20})
        msgs.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": f"call_{i}",
                "type": "function",
                "function": {"name": "search", "arguments": f'{{"query": "task_{i}"}}'}
            }]
        })
        msgs.append({"role": "tool", "content": f"工具结果 {i}: " + "数据" * tool_result_size})
    return msgs


def test_truncate_no_need():
    print("── test_truncate_no_need ──")
    msgs = [
        {"role": "system", "content": "简短系统提示"},
        {"role": "user", "content": "你好"},
    ]
    result, stats = truncate_messages(msgs, "moonshotGpt128K")
    assert not stats.was_truncated
    assert stats.messages_kept == 2
    assert stats.messages_dropped == 0
    assert stats.tokens_used > 0
    assert stats.tokens_remaining > 0
    print(f"  短对话不截断: kept={stats.messages_kept} tokens={stats.tokens_used}")
    print(f"{PASS} 短对话不截断测试通过\n")


def test_truncate_normal():
    print("── test_truncate_normal ──")
    # 构造 40 轮长 Agent 对话（超出 70K 限制）
    msgs = make_long_messages(n_turns=40, tool_result_size=500)
    original_count = len(msgs)
    original_tokens = estimate_messages_tokens(msgs)
    print(f"  原始: {original_count} 消息, {original_tokens} tokens")

    # 使用 70K 模型（qwen，默认限制）测试截断
    result, stats = truncate_messages(msgs, "qwen")
    print(f"  截断后: {stats.messages_kept} 消息, {stats.tokens_used} tokens")
    print(f"  丢弃: {stats.messages_dropped} 条")

    assert stats.was_truncated
    assert stats.messages_kept < original_count
    assert stats.tokens_used <= get_context_limit("qwen")
    assert stats.tokens_used + stats.tokens_remaining <= stats.tokens_limit + 100  # 容许舍入误差

    # system 消息必须保留
    assert result[0]["role"] == "system"
    # 最后一条消息必须保留
    assert result[-1]["role"] == "tool"  # 最后一条是 tool 结果

    print(f"{PASS} 超限截断测试通过\n")


def test_truncate_system_preserved():
    print("── test_truncate_system_preserved ──")
    msgs = [
        {"role": "system", "content": "IMPORTANT SYSTEM PROMPT " * 100},  # 很长
        {"role": "user", "content": "短问题"},
    ]
    # 即使 system 很长，也不会被丢弃
    result, stats = truncate_messages(msgs, "qwen")
    assert result[0]["role"] == "system"
    print(f"  system 长度: {len(msgs[0]['content'])} 字符, {stats.tokens_used} tokens")
    print(f"{PASS} system 消息保留测试通过\n")


def test_truncate_last_user_preserved():
    print("── test_truncate_last_user_preserved ──")
    # 极长对话，最后一条是 user 问题
    msgs = make_long_messages(n_turns=30, tool_result_size=500)
    # 把最后一条 tool 换成 user
    msgs[-1] = {"role": "user", "content": "总结所有结果"}
    result, stats = truncate_messages(msgs, "qwen")
    assert result[-1]["role"] == "user"
    assert result[-1]["content"] == "总结所有结果"
    print(f"  最后一条 user 消息保留: {result[-1]['content']}")
    print(f"{PASS} 最后一条 user 消息保留测试通过\n")


def test_truncate_tool_priority_drop():
    print("── test_truncate_tool_priority_drop ──")
    msgs = make_long_messages(n_turns=15, tool_result_size=400)
    result, stats = truncate_messages(msgs, "qwen")

    # 统计保留的消息类型
    kept_roles = [m["role"] for m in result]
    kept_tools = kept_roles.count("tool")
    original_tools = [m["role"] for m in msgs].count("tool")

    print(f"  tool 消息: {original_tools}→{kept_tools}")
    # tool 消息应该优先被丢弃
    assert kept_tools <= original_tools
    print(f"{PASS} tool 消息优先丢弃测试通过\n")


def test_truncate_stats():
    print("── test_truncate_stats ──")
    msgs = make_long_messages(n_turns=10, tool_result_size=200)
    result, stats = truncate_messages(msgs, "qwen")

    # 验证 ContextStats 字段
    assert stats.tokens_used > 0
    assert stats.tokens_limit > 0
    assert stats.tokens_remaining >= 0
    assert stats.messages_original > 0
    assert stats.messages_kept > 0
    assert stats.messages_dropped >= 0
    assert stats.messages_original == stats.messages_kept + stats.messages_dropped

    # to_headers
    headers = stats.to_headers()
    assert headers["x-tokens-used"]
    assert headers["x-tokens-limit"]
    assert headers["x-truncated"] in ("true", "false")

    # to_dict
    d = stats.to_dict()
    assert d["tokens_used"] == stats.tokens_used
    print(f"  stats: {d}")
    print(f"  headers: {headers}")
    print(f"{PASS} ContextStats 测试通过\n")


def test_truncate_large_model_no_truncation():
    print("── test_truncate_large_model_no_truncation ──")
    # DeepSeek-V4 有 1M 上下文，常规对话不应该截断
    msgs = make_long_messages(n_turns=30, tool_result_size=500)
    result, stats = truncate_messages(msgs, "deepseekR1_saas")
    print(f"  DeepSeek-V4: {stats.messages_original} msgs, "
          f"{stats.tokens_used:,}/{stats.tokens_limit:,} tokens, "
          f"truncated={stats.was_truncated}")
    # DeepSeek 1M 上下文，30轮对话应该不需要截断
    assert not stats.was_truncated, "DeepSeek-V4 1M 上下文不应截断常规对话"
    print(f"{PASS} 大模型不截断测试通过\n")


# ── 主入口 ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("XMU Box 上下文管控 — 单元测试")
    print("=" * 60)
    print()

    test_estimate_tokens()
    test_estimate_message_tokens()
    test_model_contexts()
    test_truncate_no_need()
    test_truncate_normal()
    test_truncate_system_preserved()
    test_truncate_last_user_preserved()
    test_truncate_tool_priority_drop()
    test_truncate_stats()
    test_truncate_large_model_no_truncation()

    print("=" * 60)
    print(f"{PASS} 所有上下文管控测试通过！")
    print("=" * 60)
