"""
晓懂 (XiaoDong) AI 助手 API 客户端
===================================

TronClass 平台内置 AI 助手"晓懂"的完整 API 封装。
复用 tronclass_api 的 Cookie Session 获取 Bearer Token，
支持 SSE 流式对话、知识图谱、知识库等全部功能。

用法:
    from tronclass_api import create_session
    from xiaodong_api import XiaoDongAPI

    session = create_session("username", "password")
    xd = XiaoDongAPI(session, course_id=88250)

    # 流式对话
    for event in xd.chat("量热法实验怎么做？"):
        if event["type"] == "message":
            print(event["answer"], end="", flush=True)
        elif event["type"] == "message_end":
            print(f"\n[DONE] message_id={event['message_id']}")

    # 非流式（收集完整回复）
    answer, meta = xd.chat_sync("简述热力学第一定律")
    print(answer)
"""

import os
import re
import json
import time
import requests
from typing import Optional, Generator, Iterator
from dataclasses import dataclass, field

# ── 常量 ──────────────────────────────────────────────────────────

BASE_URL = "https://lnt.xmu.edu.cn"
AIR_AGENT_BASE = f"{BASE_URL}/air-agent/api"
AIR_AGENT_V1 = f"{AIR_AGENT_BASE}/v1"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-CN,zh;q=0.9",
}

# 10 分钟超时（与前端一致）
STREAM_TIMEOUT = 600

# SSE 行分隔符
SSE_LINE_RE = re.compile(r"^data:\s*(\{.*\})\s*$")


# ── 数据结构 ──────────────────────────────────────────────────────

@dataclass
class Conversation:
    id: str
    title: str = ""
    course_id: int = 0
    created_at: str = ""
    updated_at: str = ""
    message_count: int = 0
    archived: bool = False
    raw: dict = field(default_factory=dict, repr=False)


@dataclass
class ChatEvent:
    """解析后的 SSE 事件"""
    type: str  # message | message_end | node_finished | workflow_started |
               # workflow_finished | error | started | completed | finished
    answer: str = ""            # 增量文本（type=message）
    conversation_id: str = ""
    message_id: str = ""
    task_id: str = ""
    title: str = ""             # 工作流节点标题（type=node_finished）
    work_flows: list = field(default_factory=list)
    retriever_resources: list = field(default_factory=list)
    remote_search: list = field(default_factory=list)
    error_message: str = ""
    error_code: int = 0
    artifacts: list = field(default_factory=list)
    raw: dict = field(default_factory=dict, repr=False)


# ── 工具函数 ──────────────────────────────────────────────────────

def _clear_proxy():
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
              "ALL_PROXY", "all_proxy"):
        os.environ.pop(k, None)


# ── SSE 解析器 ────────────────────────────────────────────────────

class SSEParser:
    """
    解析 text/event-stream 响应，逐行产出带 event 类型的 JSON 事件。

    标准 SSE 格式:
        event: message
        data: {"answer": "hello", ...}

    事件之间用空行（双换行）分隔。
    """

    def __init__(self, response: requests.Response):
        self._response = response
        self._buffer = ""

    def events(self) -> Generator[dict, None, None]:
        """迭代 SSE 事件，每个事件是一个已解析的 JSON dict（含 _event 字段）"""
        current_event = ""
        current_data = ""

        for chunk in self._response.iter_content(chunk_size=4096, decode_unicode=True):
            if chunk is None:
                continue
            if isinstance(chunk, bytes):
                chunk = chunk.decode("utf-8", errors="replace")
            self._buffer += chunk

            while "\n" in self._buffer:
                line, self._buffer = self._buffer.split("\n", 1)

                # 空行 → 事件结束
                if line.strip() == "":
                    if current_data:
                        try:
                            parsed = json.loads(current_data)
                            parsed["_event"] = current_event or "message"
                            yield parsed
                        except json.JSONDecodeError:
                            pass
                    current_event = ""
                    current_data = ""
                    continue

                # event: 行
                if line.startswith("event:"):
                    current_event = line[6:].strip()
                    continue

                # data: 行
                if line.startswith("data:"):
                    data_part = line[5:].strip()
                    if current_data:
                        current_data += data_part
                    else:
                        current_data = data_part
                    continue

                # id: 行或 retry: 行 → 忽略


def _parse_sse_event(raw: dict) -> ChatEvent:
    """将原始 SSE JSON 转为 ChatEvent"""
    event_type = raw.pop("_event", "") or raw.get("event", "")

    evt = ChatEvent(
        type=event_type or "unknown",
        conversation_id=raw.get("conversation_id", ""),
        message_id=raw.get("message_id", raw.get("id", "")),
        task_id=raw.get("task_id", ""),
        raw=raw,
    )

    if event_type == "message":
        evt.answer = raw.get("answer", "")

    elif event_type == "message_end":
        pass  # 元数据已在 raw 中

    elif event_type == "node_finished":
        data = raw.get("data", {})
        evt.title = data.get("title", "")
        outputs = data.get("outputs", {})
        evt.retriever_resources = outputs.get("retriever_resources", [])
        evt.remote_search = outputs.get("remote_search", [])

    elif event_type in ("workflow_started", "workflow_finished"):
        evt.title = raw.get("data", {}).get("title", "")
        evt.work_flows = [raw.get("data", {})]

    elif event_type == "error":
        evt.error_message = raw.get("err", raw.get("message", ""))
        evt.error_code = raw.get("code", 0)

    return evt


# ── API 客户端 ────────────────────────────────────────────────────

class XiaoDongAPI:
    """
    晓懂 AI 助手 API 客户端。

    参数:
        session: 已验证的 TronClass requests.Session（来自 tronclass_api.create_session）
        course_id: 课程 ID（从 URL 或课程列表获取）
    """

    def __init__(self, session: requests.Session, course_id: int):
        _clear_proxy()
        self._session = session
        self.course_id = course_id
        self._token: Optional[str] = None
        self._token_expires: float = 0
        self._user_no: Optional[str] = None

    # ── 认证 ──────────────────────────────────────────────────

    def _get_bearer_token(self, force: bool = False) -> str:
        """
        获取课程上下文的 Bearer Token。
        同时缓存 user_no（从 profile 获取）。
        """
        if self._token and not force and time.time() < self._token_expires:
            return self._token

        # 确保有 user_no
        if not self._user_no:
            self._fetch_user_info()

        # 课程 token
        url = f"{BASE_URL}/api/air-credit/course/{self.course_id}/token"
        resp = self._session.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        self._token = data.get("air_chat_token", "")
        if not self._token:
            raise RuntimeError(f"获取 air_chat_token 失败: {data}")

        self._token_expires = time.time() + 1800
        return self._token

    def _fetch_user_info(self):
        """获取用户信息（user_no）"""
        resp = self._session.get(
            f"{BASE_URL}/api/profile", headers=HEADERS, timeout=15
        )
        resp.raise_for_status()
        data = resp.json()
        self._user_no = data.get("user_no", data.get("username", ""))

    def _get_global_token(self) -> str:
        """获取全局 Token（不含课程上下文）"""
        url = f"{BASE_URL}/api/air-credit/user/token"
        resp = self._session.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data.get("airAccessToken", "")

    def _api_headers(self) -> dict:
        """构建带 Authorization 的请求头"""
        token = self._get_bearer_token()
        return {
            **HEADERS,
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Referer": f"{BASE_URL}/air/course/{self.course_id}",
        }

    # ── 核心：流式对话 ────────────────────────────────────────

    def chat(
        self,
        query: str,
        conversation_id: str = "",
        files: list = None,
        inputs: dict = None,
    ) -> Generator[ChatEvent, None, None]:
        """
        发送消息，流式返回 ChatEvent。

        参数:
            query: 用户问题
            conversation_id: 对话 ID（空字符串则创建新对话）
            files: 附件列表（通常为空）
            inputs: 附加输入参数（如 deep_thinking 等），默认空

        Yields:
            ChatEvent 对象
        """
        url = f"{AIR_AGENT_V1}/chat-messages"
        body = {
            "query": query,
            "response_mode": "streaming",
            "user": self._user_no or "",
            "conversation_id": conversation_id,
            "inputs": inputs or {},
            "files": files or [],
        }

        resp = self._session.post(
            url,
            headers=self._api_headers(),
            json=body,
            stream=True,
            timeout=STREAM_TIMEOUT,
        )
        resp.raise_for_status()

        parser = SSEParser(resp)
        for raw_event in parser.events():
            yield _parse_sse_event(raw_event)

    def chat_sync(self, query: str, **kwargs) -> tuple[str, dict]:
        """
        同步（非流式）发送消息，等待完整回复。

        返回: (完整回答文本, 元信息 dict)
             元信息包含 conversation_id, message_id, task_id 等
        """
        chunks = []
        meta = {}
        for evt in self.chat(query, **kwargs):
            if evt.type == "message":
                chunks.append(evt.answer)
            elif evt.type == "message_end":
                meta = {
                    "conversation_id": evt.conversation_id,
                    "message_id": evt.message_id,
                    "task_id": evt.task_id,
                }
            elif evt.type == "error":
                raise RuntimeError(f"AI 错误 [{evt.error_code}]: {evt.error_message}")
        return "".join(chunks), meta

    # ── 对话管理 ──────────────────────────────────────────────

    def get_conversations(
        self,
        page_size: int = 20,
        before: str = "",
    ) -> list[Conversation]:
        """
        获取课程对话列表。

        参数:
            page_size: 每页数量
            before: 游标（上一页最后一条的 id）
        """
        url = f"{AIR_AGENT_V1}/context-conversations"
        params = {"page_size": page_size}
        if before:
            params["before"] = before

        resp = self._session.get(
            url, headers=self._api_headers(), params=params, timeout=30
        )
        resp.raise_for_status()
        data = resp.json()

        conversations = []
        for item in data.get("data", []):
            conv = Conversation(
                id=item.get("id", ""),
                title=item.get("title", ""),
                course_id=item.get("course_id", self.course_id),
                created_at=item.get("created_at", ""),
                updated_at=item.get("updated_at", ""),
                message_count=item.get("message_count", 0),
                archived=item.get("archived", False),
                raw=item,
            )
            conversations.append(conv)
        return conversations

    def get_messages(
        self,
        conversation_id: str,
        limit: int = 50,
        before: str = "",
    ) -> list[dict]:
        """
        获取对话历史消息。

        参数:
            conversation_id: 对话 ID
            limit: 返回条数
            before: 游标（上一页最后一条的 message_id）
        """
        url = f"{AIR_AGENT_V1}/messages"
        params = {
            "conversation_id": conversation_id,
            "limit": limit,
        }
        if before:
            params["before"] = before

        resp = self._session.get(
            url, headers=self._api_headers(), params=params, timeout=30
        )
        resp.raise_for_status()
        return resp.json().get("data", [])

    # ── 消息操作 ──────────────────────────────────────────────

    def stop_message(self, task_id: str) -> dict:
        """停止正在生成的回复"""
        url = f"{AIR_AGENT_V1}/chat-messages/{task_id}/stop"
        resp = self._session.post(url, headers=self._api_headers(), timeout=10)
        resp.raise_for_status()
        return resp.json()

    def get_suggested(self, message_id: str) -> list[str]:
        """获取推荐追问"""
        url = f"{AIR_AGENT_V1}/messages/{message_id}/suggested"
        resp = self._session.get(url, headers=self._api_headers(), timeout=15)
        resp.raise_for_status()
        data = resp.json()
        return [item.get("title", "") for item in data.get("data", [])]

    def send_feedback(
        self, message_id: str, rating: str = "", category: str = "", comment: str = ""
    ) -> dict:
        """
        提交消息反馈。

        参数:
            message_id: 消息 ID
            rating: 评分（like / dislike）
            category: 反馈类别
            comment: 反馈文本
        """
        url = f"{AIR_AGENT_V1}/messages/{message_id}/feedbacks"
        body = {
            "rating": rating,
            "category": category,
            "comment": comment,
        }
        resp = self._session.post(
            url, headers=self._api_headers(), json=body, timeout=10
        )
        resp.raise_for_status()
        return resp.json()

    # ── 知识图谱 ──────────────────────────────────────────────

    def get_knowledge_graph(self) -> dict:
        """获取课程知识图谱"""
        url = f"{AIR_AGENT_BASE}/knowledge-graph"
        params = {"course_id": self.course_id}
        resp = self._session.get(
            url, headers=self._api_headers(), params=params, timeout=30
        )
        resp.raise_for_status()
        return resp.json()

    def generate_knowledge_graph(self) -> Generator[ChatEvent, None, None]:
        """生成/刷新知识图谱（流式返回进度）"""
        url = f"{AIR_AGENT_BASE}/knowledge-graph/generate"
        body = {"course_id": self.course_id}

        resp = self._session.post(
            url,
            headers=self._api_headers(),
            json=body,
            stream=True,
            timeout=STREAM_TIMEOUT,
        )
        resp.raise_for_status()

        parser = SSEParser(resp)
        for raw_event in parser.events():
            yield _parse_sse_event(raw_event)

    def save_knowledge_graph(self, data: dict) -> dict:
        """保存知识图谱"""
        url = f"{AIR_AGENT_BASE}/knowledge-graph/save"
        body = {"course_id": self.course_id, **data}
        resp = self._session.post(
            url, headers=self._api_headers(), json=body, timeout=30
        )
        resp.raise_for_status()
        return resp.json()

    def get_knowledge_graph_hierarchy(self) -> dict:
        """获取知识图谱层级结构"""
        url = f"{AIR_AGENT_BASE}/knowledge-graph/hierarchy"
        params = {"course_id": self.course_id}
        resp = self._session.get(
            url, headers=self._api_headers(), params=params, timeout=30
        )
        resp.raise_for_status()
        return resp.json()

    def get_graph_node(self, node_id: str) -> dict:
        """获取知识图谱单个节点"""
        url = f"{AIR_AGENT_BASE}/knowledge-graph/nodes/{node_id}"
        resp = self._session.get(url, headers=self._api_headers(), timeout=15)
        resp.raise_for_status()
        return resp.json()

    # ── 知识库 ────────────────────────────────────────────────

    def get_knowledge_bases(self) -> list[dict]:
        """获取课程知识库列表"""
        url = f"{AIR_AGENT_BASE}/kbs"
        params = {"course_id": self.course_id}
        resp = self._session.get(
            url, headers=self._api_headers(), params=params, timeout=30
        )
        resp.raise_for_status()
        return resp.json().get("data", [])

    def get_kb_resources(self, kb_id: str) -> list[dict]:
        """获取知识库资源列表"""
        url = f"{AIR_AGENT_BASE}/kbs/{kb_id}/resources"
        resp = self._session.get(url, headers=self._api_headers(), timeout=30)
        resp.raise_for_status()
        return resp.json().get("data", [])

    # ── 其他 ──────────────────────────────────────────────────

    def get_course_guides(self) -> list[dict]:
        """获取课程导学对话"""
        url = f"{AIR_AGENT_BASE}/conversations/course-guides"
        params = {"course_id": self.course_id}
        resp = self._session.get(
            url, headers=self._api_headers(), params=params, timeout=30
        )
        resp.raise_for_status()
        return resp.json().get("data", [])

    def get_context_issues(self) -> list[dict]:
        """获取课程热门问题（Top Issues）"""
        url = f"{AIR_AGENT_V1}/context-top-issues"
        resp = self._session.get(
            url,
            headers=self._api_headers(),
            params={"course_id": self.course_id},
            timeout=15,
        )
        resp.raise_for_status()
        return resp.json().get("data", [])

    def get_artifacts(self, conversation_id: str = "", message_id: str = "") -> list[dict]:
        """获取对话产物（如 AI 生成的代码、文档等）"""
        url = f"{AIR_AGENT_BASE}/artifacts"
        params = {}
        if conversation_id:
            params["conversation_id"] = conversation_id
        if message_id:
            params["message_id"] = message_id
        resp = self._session.get(
            url, headers=self._api_headers(), params=params, timeout=15
        )
        resp.raise_for_status()
        return resp.json().get("data", [])

    def get_site_config(self) -> dict:
        """获取站点/AI 配置（模型、参数等）"""
        url = f"{AIR_AGENT_V1}/site"
        resp = self._session.get(url, headers=self._api_headers(), timeout=15)
        resp.raise_for_status()
        return resp.json()

    def get_credit_info(self) -> dict:
        """获取当前课程 AI 使用额度"""
        url = f"{BASE_URL}/api/air-credit/course/{self.course_id}/chat-usage-info"
        resp = self._session.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        return resp.json()

    def get_recent_conversations(self, limit: int = 5) -> list[dict]:
        """获取全局最近对话"""
        url = f"{BASE_URL}/api/air-agent/recent-conversations"
        resp = self._session.get(
            url, headers=HEADERS, params={"limit": limit}, timeout=15
        )
        resp.raise_for_status()
        return resp.json().get("data", [])


# ── CLI 演示 ──────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    from tronclass_api import create_session

    if len(sys.argv) < 3:
        print("用法: python xiaodong_api.py <username> <course_id>")
        print("示例: python xiaodong_api.py zhangsan 88250")
        sys.exit(1)

    username = sys.argv[1]
    course_id = int(sys.argv[2])

    # 读取密码（不显示在命令行中）
    import getpass
    password = getpass.getpass(f"TronClass 密码 ({username}): ")

    # 获取 Session
    print("[1/3] 登录 TronClass ...")
    session = create_session(username, password)
    if not session:
        print("登录失败")
        sys.exit(1)
    print("      登录成功")

    # 初始化晓懂
    print(f"[2/3] 初始化晓懂 (course={course_id}) ...")
    xd = XiaoDongAPI(session, course_id)
    token = xd._get_bearer_token()
    print(f"      Token: {token[:20]}...")

    # 交互式对话
    print("[3/3] 进入对话模式")
    print("      输入内容后，空行（直接回车）发送")
    print("      /quit 退出  /new 新对话  /cancel 取消当前输入\n")
    conv_id = ""

    while True:
        # ── 多行输入 ──────────────────────────────────────────
        lines = []
        first = True
        while True:
            try:
                prompt = "You > " if first else "...   "
                line = input(prompt)
            except (EOFError, KeyboardInterrupt):
                print("\n再见！")
                sys.exit(0)

            # 首行特殊命令
            if first and line.strip() == "/quit":
                print("再见！")
                sys.exit(0)
            if first and line.strip() == "/new":
                conv_id = ""
                print("[新对话]\n")
                break
            if first and line.strip() == "/cancel":
                print("[取消]\n")
                break

            # 空行 → 发送
            if line.strip() == "":
                if first:
                    continue  # 首行无输入，重新提示
                break  # 非首行空行，发送

            lines.append(line)
            first = False

        if not lines:
            continue  # /new 或首行空输入

        query = "\n".join(lines)

        # ── 发送流式请求 ──────────────────────────────────────
        print("晓懂 > ", end="", flush=True)
        try:
            for evt in xd.chat(query, conversation_id=conv_id):
                if evt.type == "message":
                    print(evt.answer, end="", flush=True)
                elif evt.type == "message_end":
                    conv_id = evt.conversation_id
                elif evt.type == "error":
                    print(f"\n[ERROR] {evt.error_message}")
        except Exception as e:
            print(f"\n[异常] {e}")
        print("\n")
