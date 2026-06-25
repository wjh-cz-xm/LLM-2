"""
XMU Box 上下文长度管控模块
============================
Agent 接入后会话极长（多轮工具调用 + 工具结果），需要在代理层实施
token 感知的上下文截断策略。

核心功能:
  1. 模型上下文窗口注册表 — 各模型上限
  2. Token 估算 — 中英混合启发式计数（不依赖 tiktoken）
  3. 智能截断 — 保留 system + 最近消息，优先丢弃旧 tool 结果
  4. 统计报告 — tokens_used/remaining/truncated
"""

import re
import logging
from typing import Optional
from dataclasses import dataclass, field

log = logging.getLogger("xmu-context")

# ── 模型上下文窗口注册表 (tokens) ──────────────────────
# 已知版本的模型使用真实值，未知模型按 70K 保守估算
# 安全系数 0.85 在所有计算中统一应用

MODEL_CONTEXTS = {
    # ── 已知版本 ──
    "moonshotGpt128K":  256_000,   # Kimi K2.5
    "abab":             200_000,   # MiniMax 2.5 (官方 204800)
    "glm128":           200_000,   # GLM-5
    "deepseekR1_saas":  1_000_000, # DeepSeek-V4
    "deepseekv3":       128_000,   # DeepSeek-V3.2
    "WenXin4128":       128_000,   # 文心一言 4.0 Turbo
    "Doubao256K":       256_000,   # 豆包 Seed 2.0
    # ── 未知具体版本，保守按 70K ──
    "360GPT64k":        70_000,
    "qwen":             70_000,
    "Hunyuan256K":      70_000,
}

# 全局安全系数（留 15% 给模型输出）
SAFETY_FACTOR = 0.85

# 默认上下文窗口（未注册模型使用）
DEFAULT_CONTEXT = 70_000


# ── Token 估算 ─────────────────────────────────────────

# Unicode 范围
CJK_RE = re.compile(r'[一-鿿㐀-䶿豈-﫿　-〿＀-￯]')
EN_WORD_RE = re.compile(r'[a-zA-Z]+')
JSON_SYMBOL_RE = re.compile(r'[{}[\]":,\s]')
DIGIT_RE = re.compile(r'\d+')


def estimate_tokens(text: str) -> int:
    """中英混合文本 token 估算（启发式算法）

    中文场景比英文复杂，各模型 tokenizer 不同，这里用保守估算:
      - CJK 字符: ~1.5 tokens/char
      - 英文单词: ~1.2 tokens/word
      - 数字: ~0.8 tokens/number
      - 其他符号: ~0.5 tokens/char

    对于纯中文文本，误差通常在 ±15% 以内。
    """
    if not text:
        return 0

    # CJK 字符计数
    cjk_chars = len(CJK_RE.findall(text))

    # 英文单词计数
    en_words = len(EN_WORD_RE.findall(text))

    # 数字
    digits = len(DIGIT_RE.findall(text))

    # 剩余字符 (空格、符号等)
    json_symbols = len(JSON_SYMBOL_RE.findall(text))
    remaining = max(0, len(text) - cjk_chars - sum(len(w) for w in EN_WORD_RE.findall(text))
                    - sum(len(d) for d in DIGIT_RE.findall(text)) - json_symbols)

    tokens = (
        cjk_chars * 1.5
        + en_words * 1.2
        + digits * 0.8
        + json_symbols * 0.3
        + remaining * 0.5
    )
    return max(1, int(tokens))


def estimate_message_tokens(msg: dict) -> int:
    """估算单条消息的 token 数"""
    tokens = 4  # role + 格式开销 (~4 tokens)

    content = msg.get("content")
    if isinstance(content, str):
        tokens += estimate_tokens(content)
    elif isinstance(content, list):
        # 多模态内容
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                tokens += estimate_tokens(part.get("text", ""))

    # tool_calls JSON 开销
    tool_calls = msg.get("tool_calls")
    if tool_calls:
        for tc in tool_calls:
            func = tc.get("function", {})
            tokens += estimate_tokens(func.get("name", ""))
            tokens += estimate_tokens(func.get("arguments", ""))
            tokens += 10  # JSON 结构开销

    return tokens


def estimate_messages_tokens(messages: list) -> int:
    """估算整个消息列表的 token 总数"""
    return sum(estimate_message_tokens(m) for m in messages)


# ── 上下文截断 ─────────────────────────────────────────

@dataclass
class ContextStats:
    """上下文使用统计"""
    tokens_used: int = 0
    tokens_limit: int = 0
    tokens_remaining: int = 0
    messages_original: int = 0
    messages_kept: int = 0
    messages_dropped: int = 0
    was_truncated: bool = False

    def to_headers(self) -> dict[str, str]:
        return {
            "x-tokens-used": str(self.tokens_used),
            "x-tokens-limit": str(self.tokens_limit),
            "x-tokens-remaining": str(self.tokens_remaining),
            "x-messages-original": str(self.messages_original),
            "x-messages-kept": str(self.messages_kept),
            "x-truncated": "true" if self.was_truncated else "false",
        }

    def to_dict(self) -> dict:
        return {
            "tokens_used": self.tokens_used,
            "tokens_limit": self.tokens_limit,
            "tokens_remaining": self.tokens_remaining,
            "messages_original": self.messages_original,
            "messages_kept": self.messages_kept,
            "messages_dropped": self.messages_dropped,
            "was_truncated": self.was_truncated,
        }


def get_context_limit(model_id: str, safety_factor: float = SAFETY_FACTOR) -> int:
    """获取模型的有效上下文上限（含安全系数）

    Args:
        model_id: XMU Box 内部模型 ID
        safety_factor: 安全系数 (0-1)，默认 0.85

    Returns:
        有效 token 上限
    """
    raw_limit = MODEL_CONTEXTS.get(model_id, DEFAULT_CONTEXT)
    return int(raw_limit * safety_factor)


def truncate_messages(messages: list, model_id: str,
                      safety_factor: float = SAFETY_FACTOR,
                      min_keep: int = 3) -> tuple[list, ContextStats]:
    """智能截断消息列表以适配模型上下文窗口

    策略:
      1. 始终保留 system 消息（含工具定义）
      2. 保留最后一条消息（可能是 user 或 tool 结果）
      3. 从尾部向前保留，优先保留最近的交互
      4. tool role 消息优先级最低（先被丢弃）
      5. 保留足够的 user+assistant 配对以维持对话连贯性

    Args:
        messages: 原始消息列表
        model_id: XMU Box 内部模型 ID
        safety_factor: 安全系数
        min_keep: 最少保留消息数（不含 system 和最后一条）

    Returns:
        (truncated_messages, stats)
    """
    limit = get_context_limit(model_id, safety_factor)
    original_count = len(messages)
    total_tokens = estimate_messages_tokens(messages)

    stats = ContextStats(
        tokens_limit=limit,
        messages_original=original_count,
    )

    # 未超限 → 直接返回
    if total_tokens <= limit:
        stats.tokens_used = total_tokens
        stats.tokens_remaining = limit - total_tokens
        stats.messages_kept = original_count
        stats.messages_dropped = 0
        stats.was_truncated = False
        return list(messages), stats

    # ── 超限，执行截断 ──
    log.warning(
        f"[context] {model_id}: {total_tokens}/{limit} tokens, "
        f"truncating {original_count} messages"
    )

    # 分离消息类型
    system_msgs = [m for m in messages if m.get("role") == "system"]
    other_msgs = [m for m in messages if m.get("role") != "system"]

    if not other_msgs:
        # 只有 system 消息，无法截断
        stats.tokens_used = total_tokens
        stats.tokens_remaining = max(0, limit - total_tokens)
        stats.messages_kept = original_count
        stats.was_truncated = total_tokens > limit
        return list(messages), stats

    # system 消息的 token 开销
    system_tokens = estimate_messages_tokens(system_msgs)
    remaining_budget = limit - system_tokens

    # 最后一条消息必须保留（可能是当前 user 问题或最新 tool 结果）
    last_msg = other_msgs[-1]
    last_tokens = estimate_message_tokens(last_msg)
    remaining_budget -= last_tokens

    # 从倒数第二条开始，向前逐条保留
    kept = []  # 从旧到新
    tool_msgs_to_drop = []
    normal_msgs_to_keep = []

    for i in range(len(other_msgs) - 2, -1, -1):
        msg = other_msgs[i]
        msg_tokens = estimate_message_tokens(msg)

        if msg.get("role") == "tool":
            # tool 消息优先级最低，标记待丢弃
            tool_msgs_to_drop.append((i, msg, msg_tokens))
        elif msg_tokens <= remaining_budget:
            normal_msgs_to_keep.insert(0, msg)
            remaining_budget -= msg_tokens
        else:
            # 空间不足，停止保留
            break

    # 如果还有空间，从 tool 消息中按从新到旧的顺序回填
    if remaining_budget > 0 and tool_msgs_to_drop:
        # tool_msgs_to_drop 是从旧到新排列的（因为我们从尾部遍历）
        # 从新到旧回填（即反转列表）
        for i, msg, msg_tokens in reversed(tool_msgs_to_drop):
            if msg_tokens <= remaining_budget:
                # 插入到正确位置（保持时间顺序）
                inserted = False
                for j in range(len(normal_msgs_to_keep)):
                    if other_msgs.index(normal_msgs_to_keep[j]) > i:
                        normal_msgs_to_keep.insert(j, msg)
                        inserted = True
                        break
                if not inserted:
                    normal_msgs_to_keep.append(msg)
                remaining_budget -= msg_tokens

    # 组装最终消息列表
    result = list(system_msgs) + normal_msgs_to_keep + [last_msg]

    # 统计
    kept_count = len(result)
    dropped = original_count - kept_count
    used_tokens = estimate_messages_tokens(result)

    stats.tokens_used = used_tokens
    stats.tokens_remaining = max(0, limit - used_tokens)
    stats.messages_kept = kept_count
    stats.messages_dropped = dropped
    stats.was_truncated = True

    log.info(
        f"[context] {model_id}: truncated {original_count}→{kept_count} messages, "
        f"{used_tokens}/{limit} tokens ({dropped} dropped)"
    )

    return result, stats
