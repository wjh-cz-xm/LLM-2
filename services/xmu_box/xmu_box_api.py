"""
XMU Box AI API Wrapper
厦门大学 box.xmu.edu.cn 平台 AI 服务 Python 封装

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
API 端点体系 (2026-06-25 更新):
  ┌─ 统一 SaaS Search API (aiapi/saas)  ← 所有模型走这里
  │  端点:  /aiapi/saas/saasAiSearch/chatStream (流式 SSE)
  │  格式:  {messages: [{role, content}]}  (OpenAI 兼容)
  │  模型:  360GPT64k, deepseekR1_saas(=V4), deepseekv3, qwen,
  │         moonshotGpt128K, glm128, abab, Doubao256K,
  │         Hunyuan256K, WenXin4128 (通过 gptType 切换)
  │  能力:  ✅ 联网搜索 (search: true) — 全部 10 个模型
  │         ✅ 深度思考 (deepThinking: true) — 全部支持参数
  │         ✅ 引文标注 ([[n]] 格式)
  │
  │ 注: deepseekR1_saas 实际背后是 DeepSeek-V4
  │     (服务端标注确认)。360GPT64k 等有强制思考(reasoning_content)。
  │
  └─ 旧版 Chat API (aiapi) — @deprecated 保留兼容
     端点:  /aiapi/gpt/aiFile/chat / /aiapi/assistant/chat/chatStream
     状态:  网站前端已不再使用, 但仍可调用。

用法:
    from xmu_box_api import XmuBoxAI
    ai = XmuBoxAI("学号", "密码")
    ai.login()
    for chunk, meta in ai.search_chat_stream("你好", gpt_type="360GPT64k", search=True):
        print(chunk, end="", flush=True)
"""

import os
import re
import json
import time
import base64
import random
import requests
from typing import Optional, Iterator, Tuple, List, Dict, Any
from urllib.parse import urlparse, parse_qs
from Crypto.Cipher import AES


# ── 常量 ─────────────────────────────────────────────
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-CN,zh;q=0.9",
}

LOGIN_URL = "https://ids.xmu.edu.cn/authserver/login"
BOX_BASE = "https://box.xmu.edu.cn"
AES_CHARS = "ABCDEFGHJKMNPQRSTWXYZabcdefhijkmnprstwxyz2345678"

# ── 旧版 API 端点 ────────────────────────────────────
API_CHAT = "/aiapi/gpt/aiFile/chat"
API_CHAT_STREAM = "/aiapi/assistant/chat/chatStream"
API_MODELS = "/aiapi/assistant/chat/getGPTTypes"
API_SESSION_GET = "/aiapi/session/getSession"
API_SESSION_UPDATE = "/aiapi/session/update"
API_SESSION_CLEAN = "/aiapi/session/clean"
API_SESSION_DELETE = "/aiapi/session/delete"
API_SESSION_HISTORY = "/aiapi/session/getHistorySession"
API_SET_GPT_TYPE = "/aiapi/assistant/chat/setGPTType"
API_AIWRITER_TYPES = "/aiapi/gpt/aiwriter/getGPTTypes"
API_AIWRITER_TIPS = "/aiapi/gpt/aiwriter/tips"
API_AIWRITER_SAVE = "/aiapi/gpt/aiwriter/saveAsFile"
API_AIDOC_TEMPLATES = "/aiapi/aidoc/template/list"
API_AIDOC_CREATE = "/aiapi/aidoc/generate/createFile"
API_AIDOC_OUTLINE = "/aiapi/aidoc/generate/outline"
API_AIDOC_TEXT = "/aiapi/aidoc/generate/text"
API_KNOWLEDGE_LIST = "/aiapi/zsh/knowledgeGpt/list"
API_TIPS_GET = "/aiapi/tips/getTip"

# ── 新版 SaaS Search API 端点 ───────────────────────
API_SAAS_SEARCH_CHAT_STREAM = "/aiapi/saas/saasAiSearch/chatStream"

# 清除系统代理
for var in ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy', 'ALL_PROXY', 'all_proxy']:
    os.environ.pop(var, None)


# ── 密码加密 ──────────────────────────────────────────
def _random_string(n: int) -> str:
    return ''.join(random.choice(AES_CHARS) for _ in range(n))


def _pad(data: str) -> str:
    pad_len = 16 - (len(data) % 16)
    return data + chr(pad_len) * pad_len


def _encrypt_password(password: str, salt: str) -> str:
    plaintext = _random_string(64) + password
    key = salt.encode()
    iv = _random_string(16).encode()
    cipher = AES.new(key, AES.MODE_CBC, iv)
    encrypted = cipher.encrypt(_pad(plaintext).encode())
    return base64.b64encode(encrypted).decode()


# ── 主类 ─────────────────────────────────────────────
class XmuBoxAI:
    """XMU Box AI 平台 API 封装

    推荐使用 SaaS Search API (search_chat_stream) — 支持所有 10 个模型+搜索+思考。
    旧版 aiapi (chat/chat_stream) 标记为 @deprecated，保留兼容。
    """

    def __init__(self, username: str = None, password: str = None,
                 session_file: str = None):
        self.username = username
        self.password = password
        self.session_file = session_file or os.path.join(
            os.path.expanduser("~"), ".llm2", "xmu_box_session.json"
        )
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self._models_cache = None
        self._current_model = "360GPT"

    # ── 登录 ──────────────────────────────────────
    def login(self, username: str = None, password: str = None) -> bool:
        """登录 box.xmu.edu.cn（CAS SSO + 亿方云 session）"""
        username = username or self.username
        password = password or self.password

        if not username or not password:
            raise ValueError("需要提供 username 和 password")

        if self._restore_session():
            if self._verify_session():
                self.username = username
                self.password = password
                return True

        url = f"{BOX_BASE}/"
        for _ in range(5):
            res = self.session.get(url, allow_redirects=False)
            if res.status_code in (301, 302, 303, 307, 308):
                url = res.headers.get('location', '')
                if not url: break
                if url.startswith('/'):
                    url = f"https://{urlparse(res.url).netloc}{url}"
            else:
                break

        if "ids.xmu.edu.cn" not in url:
            return False

        cas_page = self.session.get(url, allow_redirects=False)
        html = cas_page.text

        salt_m = re.search(r'id="pwdEncryptSalt"\s+value="([^"]+)"', html)
        exec_m = re.search(r'name="execution"\s+value="([^"]+)"', html)
        lt_m = re.search(r'name="lt"\s+value="([^"]*)"', html)

        if not salt_m or not exec_m:
            return False

        salt = salt_m.group(1)
        execution = exec_m.group(1)
        lt = lt_m.group(1) if lt_m else ''

        enc = _encrypt_password(password, salt)
        query_params = {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}
        data = {
            "username": username, "password": enc, "captcha": '',
            "_eventId": "submit", "cllt": "userNameLogin",
            "dllt": "generalLogin", "lt": lt, "execution": execution,
        }
        cookies = {
            'org.springframework.web.servlet.i18n.CookieLocaleResolver.LOCALE': 'zh_CN'
        }

        login_res = self.session.post(
            LOGIN_URL, data=data, cookies=cookies,
            params=query_params, allow_redirects=False
        )

        if login_res.status_code != 302:
            return False

        loc = login_res.headers['location']
        for _ in range(10):
            res = self.session.get(loc, allow_redirects=False)
            if res.status_code in (301, 302, 303, 307, 308):
                loc = res.headers.get('location', '')
                if not loc: break
                if loc.startswith('/'):
                    loc = f"https://{urlparse(res.url).netloc}{loc}"
            else:
                break

        self.session.get(f"{BOX_BASE}/desktop")

        self.username = username
        self.password = password
        self._save_session()
        return True

    def _verify_session(self) -> bool:
        try:
            r = self._get(API_MODELS)
            return r.status_code == 200 and r.json().get('success')
        except Exception:
            return False

    def _save_session(self):
        try:
            cj = requests.utils.dict_from_cookiejar(self.session.cookies)
            with open(self.session_file, 'w', encoding='utf-8') as f:
                json.dump(cj, f, ensure_ascii=False)
        except Exception:
            pass

    def _restore_session(self) -> bool:
        try:
            with open(self.session_file, 'r', encoding='utf-8') as f:
                cj = json.load(f)
            self.session.cookies = requests.utils.cookiejar_from_dict(cj)
            return True
        except (FileNotFoundError, json.JSONDecodeError):
            return False

    # ── HTTP 辅助 ─────────────────────────────────
    def _api_headers(self, referer: str = None):
        return {
            "X-Requested-With": "XMLHttpRequest",
            "Referer": referer or f"{BOX_BASE}/desktop",
        }

    def _saas_headers(self):
        """SaaS Search API 需要的特殊 headers"""
        return {
            "X-Requested-With": "XMLHttpRequest",
            "Referer": f"{BOX_BASE}/kbase-web/v4/aikbase",
            "Origin": f"{BOX_BASE}",
            "X-Accel-Buffering": "no",
        }

    def _get(self, path, params=None, **kwargs):
        h = {**self._api_headers(), "Accept": "application/json"}
        return self.session.get(f"{BOX_BASE}{path}", headers=h, params=params, **kwargs)

    def _post(self, path, data=None, stream_accept=False, **kwargs):
        h = {**self._api_headers(), "Content-Type": "application/json"}
        h["Accept"] = "text/event-stream" if stream_accept else "application/json"
        return self.session.post(f"{BOX_BASE}{path}", headers=h, json=data, **kwargs)

    def _saas_post(self, path, data=None, stream=False, **kwargs):
        """SaaS Search API POST"""
        h = {**self._saas_headers(), "Content-Type": "application/json"}
        h["Accept"] = "text/event-stream" if stream else "application/json"
        return self.session.post(f"{BOX_BASE}{path}", headers=h, json=data, **kwargs)

    # ── 模型管理 ──────────────────────────────────
    def list_models(self, refresh: bool = False) -> list[dict]:
        """获取可用模型列表（旧版 aiapi 的 15 个模型）

        Returns:
            list[dict]: 模型信息，包含 type, name, tags, deepThinking 等
        """
        if self._models_cache and not refresh:
            return self._models_cache

        r = self._get(API_MODELS)
        if r.status_code == 200:
            data = r.json()
            if data.get('success'):
                self._models_cache = data['data']
                return self._models_cache
        return []

    def list_all_models(self, refresh: bool = False) -> list[dict]:
        """获取当前网站实际使用的模型列表 (bizType=ai_search)

        返回 SaaS 端点支持的 10 个模型（新模型名）。
        fallback 到旧版 getGPTTypes。
        """
        if self._models_cache and not refresh:
            return self._models_cache
        r = self._get(API_MODELS, params={"bizType": "ai_search"})
        if r.status_code == 200:
            data = r.json()
            if data.get('success') and data.get('data'):
                self._models_cache = data['data']
                return self._models_cache
        return self.list_models(refresh=refresh)

    def get_model(self, model_type: str = None) -> Optional[dict]:
        """获取指定模型信息"""
        models = self.list_all_models()
        target = model_type or self._current_model
        for m in models:
            if m.get('type', m.get('name', '')) == target:
                return m
        return None

    def set_model(self, model_type: str) -> bool:
        """切换旧版 aiapi 的 AI 模型

        Args:
            model_type: 模型类型标识，如 '360GPT', 'deepseek', 'qwen' 等
        """
        r = self._get(API_SET_GPT_TYPE, params={"gptType": model_type})
        if r.status_code == 200:
            data = r.json()
            if data.get('success'):
                self._current_model = model_type
                return True
        return False

    @property
    def current_model(self) -> str:
        return self._current_model

    # ── 会话管理 ──────────────────────────────────
    def list_sessions(self, session_type: str = "ai_portal",
                      page_size: int = 20, page_num: int = 1) -> list[dict]:
        params = {
            "sessionType": session_type,
            "pageSize": page_size,
            "pageNum": page_num
        }
        r = self._get(API_SESSION_GET, params=params)
        if r.status_code == 200:
            data = r.json()
            if data.get('success'):
                return data.get('data', [])
        return []

    def create_session(self, title: str = "新对话",
                       session_type: str = "ai_portal") -> Optional[str]:
        r = self._post(API_SESSION_UPDATE, {
            "sessionType": session_type,
            "sessionName": title,
            "sessionId": "",
        })
        if r.status_code == 200:
            data = r.json()
            if data.get('success'):
                return data.get('data', {}).get('sessionId', '')
        return None

    def delete_session(self, session_id: str) -> bool:
        r = self._post(API_SESSION_DELETE, {"sessionId": session_id})
        return r.status_code == 200

    def get_history(self, session_id: str,
                    page_size: int = 20, page_num: int = 1) -> list[dict]:
        params = {
            "sessionId": session_id,
            "pageSize": page_size,
            "pageNum": page_num,
        }
        r = self._get(API_SESSION_HISTORY, params=params)
        if r.status_code == 200:
            data = r.json()
            if data.get('success'):
                return data.get('data', [])
        return []

    # ═══════════════════════════════════════════════
    # 旧版 Chat API (aiapi) — @deprecated
    # ═══════════════════════════════════════════════

    def chat(self, question: str, session_id: str = "",
             session_type: str = "ai_portal", intent: str = "chat",
             ai_file_id: str = None, **extra_params) -> Optional[str]:
        """@deprecated 非流式聊天（旧版 aiapi）。请用 search_chat()。"""
        body = {
            "question": question, "sessionId": session_id,
            "sessionType": session_type, "intent": intent,
            **extra_params,
        }
        if ai_file_id:
            body["aiFileId"] = ai_file_id

        r = self._post(API_CHAT, body)
        if r.status_code == 200:
            data = r.json()
            if data.get('success'):
                return data.get('data', '')
        return None

    def chat_stream(self, question: str, session_id: str = "",
                    session_type: str = "ai_portal", intent: str = "chat",
                    ai_file_id: str = None) -> Iterator[str]:
        """@deprecated 流式聊天（旧版 aiapi）。请用 search_chat_stream()。"""
        body = {
            "question": question, "sessionId": session_id,
            "sessionType": session_type, "intent": intent,
        }
        if ai_file_id:
            body["aiFileId"] = ai_file_id

        r = self._post(API_CHAT_STREAM, body, stream=True, stream_accept=True)
        if r.status_code != 200:
            return

        for line in r.iter_lines():
            if not line: continue
            line = line.decode('utf-8')
            if line.startswith('data:'):
                try:
                    event = json.loads(line[5:].strip())
                    choices = event.get('choices', [])
                    if choices:
                        content = choices[0].get('delta', {}).get('content', '')
                        if content:
                            yield content
                except json.JSONDecodeError:
                    pass

    # ═══════════════════════════════════════════════
    # 统一 SaaS Search Chat API（推荐）
    # ═══════════════════════════════════════════════

    def search_chat_stream(self, question: str, *,
                           search: bool = False,
                           deep_thinking: bool = False,
                           gpt_type: str = "deepseekR1_saas",
                           session_type: str = "saas_ai_search",
                           history: list = None,
                           sub_session_id: str = None,
                           library_ids: list = None,
                           file_ids: list = None,
                           mcp_ids: list = None,
                           yun_pan: bool = False,
                           ) -> Iterator[Tuple[str, str, dict]]:
        """统一流式聊天（SaaS API，支持全部 10 个模型）

        所有模型均通过 gptType 切换，均支持 search 和 deepThinking。
        deepseekR1_saas 实际为 DeepSeek-V4（服务端标注确认）。

        Args:
            question: 问题文本
            search: 联网搜索（全部模型支持）
            deep_thinking: 深度思考（全部模型支持参数，部分强制思考）
            gpt_type: 360GPT64k, deepseekR1_saas, deepseekv3, qwen,
                      moonshotGpt128K, glm128, abab, Doubao256K,
                      Hunyuan256K, WenXin4128
            history: 历史消息
            file_ids: 文件ID列表（需先 upload_file()）

        Yields:
            (content_text, reasoning_content, meta_dict)
        """
        messages = list(history) if history else []
        messages.append({"role": "user", "content": question})

        import uuid
        if not sub_session_id:
            sub_session_id = f"{int(time.time()*1000)}_{random.randint(1000000,9999999)}"

        body = {
            "messages": messages,
            "token": "",
            "sessionType": session_type,
            "chatSource": "client",
            "subSessionId": sub_session_id,
            "search": search,
            "gptType": gpt_type,
            "deepThinking": deep_thinking,
            "yunPan": yun_pan,
            "fileIds": file_ids or [],
            "libraryIds": library_ids or [],
            "libraryShareCode": "",
            "mcpIds": mcp_ids or [],
        }

        r = self._saas_post(API_SAAS_SEARCH_CHAT_STREAM, body, stream=True)

        if r.status_code != 200:
            return

        # 累积状态
        accumulated = {
            'content': '', 'think': '', 'allThink': '',
            'search_files': None, 'tool_response': None,
            'function_call': None, 'subSessionId': sub_session_id,
            'finished': False,
        }

        for line in r.iter_lines():
            if not line: continue
            line = line.decode('utf-8')
            if line.startswith('data:'):
                try:
                    event = json.loads(line[5:].strip())

                    # 收集顶层字段
                    if 'subSessionId' in event:
                        accumulated['subSessionId'] = event['subSessionId']
                    if event.get('finished'):
                        accumulated['finished'] = True

                    # search_files / tool_response / function_call
                    for key in ('search_files', 'tool_response', 'function_call'):
                        if key in event and event[key]:
                            accumulated[key] = event[key]

                    choices = event.get('choices', [])
                    if choices:
                        delta = choices[0].get('delta', {})

                        # 正式内容 + 思考内容
                        # - reasoning_content: OpenAI 标准字段（360GPT64k 使用）
                        # - think: XMU 自定义字段（备用）
                        content = delta.get('content', '')
                        reasoning = (
                            delta.get('reasoning_content', '') or
                            delta.get('think', '')
                        )

                        if content:
                            accumulated['content'] += content
                        if reasoning:
                            accumulated['think'] += reasoning

                        if content or reasoning:
                            yield (content, reasoning, accumulated)

                except json.JSONDecodeError:
                    pass

    def search_chat(self, question: str, *,
                    search: bool = False,
                    deep_thinking: bool = False,
                    history: list = None,
                    **kwargs) -> Optional[Tuple[str, str]]:
        """联网搜索非流式聊天 — 收集全部文本后返回

        Args:
            同 search_chat_stream()
        Returns:
            (完整回答文本, 推理内容) 元组，失败返回 None
        """
        content_parts = []
        reasoning_parts = []
        for text, reasoning, meta in self.search_chat_stream(
            question, search=search, deep_thinking=deep_thinking,
            history=history, **kwargs
        ):
            if text:
                content_parts.append(text)
            if reasoning:
                reasoning_parts.append(reasoning)

        if content_parts:
            return (''.join(content_parts), ''.join(reasoning_parts))
        return None

    # ── AI Writer ─────────────────────────────────
    def ai_write(self, topic: str, style: str = "general",
                 session_id: str = "") -> Iterator[str]:
        yield from self.chat_stream(
            topic, session_id=session_id,
            session_type="ai_portal", intent="write"
        )

    # ── 文件处理 ──────────────────────────────────
    def parse_url(self, url: str) -> Optional[dict]:
        r = self._post("/aiapi/gpt/aiFile/urlParse", {"url": url})
        if r.status_code == 200:
            data = r.json()
            if data.get('success'):
                return data.get('data')
        return None

    def chat_with_file(self, question: str, ai_file_id: str,
                       session_id: str = "") -> Iterator[str]:
        body = {
            "question": question, "sessionId": session_id,
            "sessionType": "ai_portal", "intent": "chat",
            "aiFileId": ai_file_id,
        }
        r = self._post(API_CHAT_STREAM, body, stream=True, stream_accept=True)
        if r.status_code != 200:
            return
        for line in r.iter_lines():
            if not line: continue
            line = line.decode('utf-8')
            if line.startswith('data:'):
                try:
                    event = json.loads(line[5:].strip())
                    choices = event.get('choices', [])
                    if choices:
                        content = choices[0].get('delta', {}).get('content', '')
                        if content:
                            yield content
                except json.JSONDecodeError:
                    pass

    # ── AI 搜索推荐 ───────────────────────────────
    def search_recommend(self) -> Optional[list]:
        r = self._post("/aiapi/gpt/aiSearch/getRecommend")
        if r.status_code == 200:
            data = r.json()
            if data.get('success'):
                return data.get('data')
        return None

    # ── 知识库 ──────────────────────────────────
    def list_knowledge(self) -> list[dict]:
        r = self._get(API_KNOWLEDGE_LIST)
        if r.status_code == 200:
            data = r.json()
            if data.get('success'):
                return data.get('data', [])
        return []

    # ── 每日提示 ─────────────────────────────────
    def daily_tip(self) -> Optional[str]:
        r = self._get(API_TIPS_GET)
        if r.status_code == 200:
            data = r.json()
            if data.get('success'):
                return data.get('data', {}).get('text', '')
        return None

    # ── AI 文档 ──────────────────────────────────
    def list_doc_templates(self) -> list[dict]:
        r = self._get(API_AIDOC_TEMPLATES)
        if r.status_code == 200:
            data = r.json()
            if data.get('success'):
                return data.get('data', [])
        return []

    def generate_outline(self, topic: str, template_id: str = "") -> Optional[dict]:
        r = self._post(API_AIDOC_OUTLINE, {
            "topic": topic, "templateId": template_id,
        })
        if r.status_code == 200:
            data = r.json()
            if data.get('success'):
                return data.get('data')
        return None

    def generate_doc_text(self, outline: list, template_id: str = "") -> Optional[str]:
        r = self._post(API_AIDOC_TEXT, {
            "outline": outline, "templateId": template_id,
        })
        if r.status_code == 200:
            data = r.json()
            if data.get('success'):
                return data.get('data', '')
        return None

    # ── 文件上传 ──────────────────────────────────
    def _get_xsrf(self) -> Optional[str]:
        """获取 XSRF-TOKEN"""
        for c in self.session.cookies:
            if c.name.upper() == 'XSRF-TOKEN':
                return c.value
        return None

    def upload_file(self, file_path: str, folder_id: int = 0,
                    xsrf_token: str = None) -> Optional[int]:
        """上传文件到亿方云，返回 file_id

        XSRF-TOKEN 需从浏览器手动获取:
        DevTools → Application → Cookies → XSRF-TOKEN → 复制值

        Returns:
            file_id (int): 可用于 search_chat_stream(file_ids=[id])
        """
        import hashlib

        token = xsrf_token or self._get_xsrf()
        if not token:
            raise ValueError(
                "需要 XSRF-TOKEN！请从浏览器 DevTools → Application → "
                "Cookies → box.xmu.edu.cn → XSRF-TOKEN 复制值传入"
            )

        file_name = os.path.basename(file_path)
        file_size = os.path.getsize(file_path)
        batch_id = hashlib.md5(f"{file_name}{int(time.time())}".encode()).hexdigest()

        h = {
            **self._saas_headers(),
            "X-XSRF-TOKEN": token,
            "X-File-Name": requests.utils.quote(file_name),
        }

        r = self.session.post(
            f"{BOX_BASE}/apps/files/presign_upload",
            headers=h,
            json={
                "batch_id": batch_id, "file_name": file_name,
                "file_size": file_size, "folder_id": folder_id,
                "is_support_resumable_upload": False, "is_upload_file": 1,
            }
        )
        if r.status_code != 200:
            raise RuntimeError(f"presign_upload 失败: {r.status_code} {r.text[:300]}")
        data = r.json()

        # 响应可能直接包含 file_id 或 upload_url
        upload_info = data.get('data', data)
        file_id = upload_info.get('file_id') or upload_info.get('id')

        upload_url = upload_info.get('upload_url') or upload_info.get('url')
        if upload_url:
            with open(file_path, 'rb') as f:
                r2 = self.session.put(upload_url, data=f)
            if r2.status_code not in (200, 204):
                raise RuntimeError(f"文件 PUT 失败: {r2.status_code}")

        if not file_id:
            raise RuntimeError(
                f"未获取到 file_id. 响应: {json.dumps(upload_info, ensure_ascii=False)[:500]}"
            )
        return file_id


# ── 便捷函数 ──────────────────────────────────────────
def quick_chat(question: str, username: str = None, password: str = None,
               model: str = "360GPT") -> Optional[str]:
    """@deprecated 快速聊天（旧版 aiapi）。请用 quick_search()。"""
    ai = XmuBoxAI(username, password)
    if not ai.login():
        raise RuntimeError("登录失败")
    if model != "360GPT":
        ai.set_model(model)
    return ai.chat(question)


def quick_search(question: str, username: str = None, password: str = None,
                 deep_thinking: bool = False, model: str = "deepseekR1_saas") -> Optional[str]:
    """快速联网搜索（新版 SaaS API，支持全模型）"""
    ai = XmuBoxAI(username, password)
    if not ai.login():
        raise RuntimeError("登录失败")
    return ai.search_chat(question, search=True, deep_thinking=deep_thinking,
                          gpt_type=model)


# ── CLI Demo ──────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding='utf-8')

    USERNAME = os.environ.get("XMU_USERNAME", "")
    PASSWORD = os.environ.get("XMU_PASSWORD", "")
    if not USERNAME or not PASSWORD:
        print("请设置环境变量 XMU_USERNAME / XMU_PASSWORD")
        sys.exit(1)

    ai = XmuBoxAI(USERNAME, PASSWORD)
    print("登录中...")
    if not ai.login():
        print("❌ 登录失败")
        sys.exit(1)
    print("✅ 登录成功\n")

    # ── 模型列表（bizType=ai_search 优先）──
    print("=" * 60)
    print("可用模型:")
    print("=" * 60)
    models = ai.list_all_models()
    if models:
        for m in models:
            mtype = m.get('type', m.get('name', '?'))
            mname = m.get('name', m.get('label', ''))
            dt = "🧠" if m.get('deepThinking') else "  "
            sr = "🔍" if m.get('search') else "  "
            print(f"  {dt}{sr} {mtype:20s} | {mname}")
    else:
        print("  (未获取到模型列表)")
    print()

    # ── SaaS 统一聊天（全模型）──
    print("=" * 60)
    print("SaaS 聊天 (360GPT64k + search=true):")
    print("=" * 60)
    for text, meta in ai.search_chat_stream("用三句话介绍厦门大学", search=True, gpt_type="360GPT64k"):
        print(text, end="", flush=True)
    print()

    # ── 旧版（deprecated）──
    print("=" * 60)
    print("旧版非流式聊天 (deprecated, 仍可用):")
    print("=" * 60)
    answer = ai.chat("请用三句话介绍厦门大学")
    print(f"  {answer}\n")
