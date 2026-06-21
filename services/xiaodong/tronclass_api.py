"""
TronClass 数字化教学平台 API 客户端
内嵌完整 OIDC 登录流程。优先从 xmu_rollcall 或本地 Cookie 缓存恢复，
绕过 IDS 验证码限制（needCaptcha=true 时无法直接登录）。
"""

import os
import re
import json
import base64
import random
import requests
from pathlib import Path
from http.cookiejar import LWPCookieJar
from typing import Optional
from Crypto.Cipher import AES

# ── 常量 ──────────────────────────────────────────────────────────

BASE_URL = "https://lnt.xmu.edu.cn"
AUTH_URL = "https://c-identity.xmu.edu.cn/auth/realms/xmu/protocol/openid-connect/auth"
TOKEN_URL = "https://c-identity.xmu.edu.cn/auth/realms/xmu/protocol/openid-connect/token"
LOGIN_API = f"{BASE_URL}/api/login?login=access_token"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9",
}

MOBILE_UA = (
    "Mozilla/5.0 (Linux; Android 6.0; Nexus 5 Build/MRA58N) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/142.0.0.0 Mobile Safari/537.36"
)

AES_CHARS = "ABCDEFGHJKMNPQRSTWXYZabcdefhijkmnprstwxyz2345678"

# Cookie 缓存路径
DATA_DIR = Path.home() / ".llm2"
COOKIE_FILE = DATA_DIR / "tronclass_cookies.txt"

# xmu_rollcall 的 Cookie 缓存（兼容读取）
XMU_COOKIE_DIR = Path.home() / ".xmu_rollcall"


# ── 工具函数 ──────────────────────────────────────────────────────

def _clear_proxy():
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
              "ALL_PROXY", "all_proxy"):
        os.environ.pop(k, None)


def _random_string(n: int) -> str:
    return ''.join(random.choice(AES_CHARS) for _ in range(n))


def _pad(data: str) -> str:
    pad_len = 16 - (len(data) % 16)
    return data + chr(pad_len) * pad_len


def _encrypt_password(password: str, salt: str) -> str:
    plaintext = _random_string(64) + password
    cipher = AES.new(salt.encode(), AES.MODE_CBC, _random_string(16).encode())
    return base64.b64encode(cipher.encrypt(_pad(plaintext).encode())).decode()


# ── Cookie 缓存（三层优先级）─────────────────────────────────────

def _verify_session(session: requests.Session) -> Optional[str]:
    """验证 Session 是否有效，返回用户名"""
    try:
        resp = session.get(f"{BASE_URL}/api/profile", headers=HEADERS, timeout=15)
        if resp.status_code == 200:
            name = resp.json().get("name", "")
            if name:
                return name
    except Exception:
        pass
    return None


def _load_xmu_rollcall_cookies() -> Optional[requests.Session]:
    """从 xmu_rollcall 的 JSON Cookie 文件恢复 Session"""
    if not XMU_COOKIE_DIR.exists():
        return None

    for cookie_file in sorted(XMU_COOKIE_DIR.glob("*.json")):
        try:
            with open(cookie_file, "r", encoding="utf-8") as f:
                cookies_dict = json.load(f)
            if not isinstance(cookies_dict, dict):
                continue

            session = requests.Session()
            session.cookies = requests.utils.cookiejar_from_dict(cookies_dict)

            name = _verify_session(session)
            if name:
                return session
        except Exception:
            continue
    return None


def _load_local_cookies() -> Optional[requests.Session]:
    """从项目自己的 Cookie 文件恢复"""
    if not COOKIE_FILE.exists():
        return None
    try:
        session = requests.Session()
        session.cookies = LWPCookieJar(str(COOKIE_FILE))
        session.cookies.load(ignore_discard=True, ignore_expires=True)
        if _verify_session(session):
            return session
    except Exception:
        pass
    return None


def _save_cookies(session: requests.Session):
    """保存 Cookie 到本地 LWP 格式"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        jar = LWPCookieJar(str(COOKIE_FILE))
        for c in session.cookies:
            jar.set_cookie(c)
        jar.save(ignore_discard=True, ignore_expires=True)
    except Exception:
        pass


# ── 完整 OIDC 登录（仅在 Cookie 缓存不可用时使用）───────────────

def _login_tronclass(username: str, password: str, debug: bool = False) -> Optional[requests.Session]:
    """
    OIDC 登录流程（需要 IDS 不要求验证码时才能成功）。
    XMU IDS 当前 needCaptcha=true，此方法大概率失败。
    """
    session = requests.Session()

    params = {
        "scope": "openid",
        "response_type": "code",
        "client_id": "TronClassH5",
        "redirect_uri": "https://c-mobile.xmu.edu.cn/identity-web-login-callback?_h5=true",
    }

    H = {"User-Agent": MOBILE_UA}

    try:
        # Step 1-3: 导航到 IDS 登录页
        r1 = session.get(AUTH_URL, headers=H, params=params, allow_redirects=False)
        loc = r1.headers.get("Location", "")
        if debug: print(f"  [1] {r1.status_code} -> {loc[:100]}")

        r2 = session.get(loc, headers=H, allow_redirects=False)
        loc = r2.headers.get("Location", "")
        if debug: print(f"  [2] {r2.status_code} -> {loc[:100]}")

        r3 = session.get(loc, headers=H, allow_redirects=False)
        if r3.status_code in (302, 303):
            loc = r3.headers.get("Location", "")
            if debug: print(f"  [3] {r3.status_code} redirect -> {loc[:100]}")
            r3 = session.get(loc, headers=H, allow_redirects=False)

        html = r3.text
        if debug: print(f"  [3] {r3.status_code} HTML {len(html)} bytes")

        # 检查是否需要验证码
        if "needCaptcha" in html:
            nc = re.search(r'needCaptcha\s*=\s*"([^"]+)"', html)
            if nc and nc.group(1) == "true":
                print("[ERROR] IDS 要求验证码，无法自动登录。")
                print("  请先在浏览器中手动登录一次 https://ids.xmu.edu.cn，")
                print("  让 CAS 建立信任会话后再试，或使用 xmu_rollcall 的 Cookie。")
                return None

        # Step 4: 提取 salt + execution
        salt_m = re.search(r'id="pwdEncryptSalt"\s+value="([^"]+)"', html)
        exec_m = re.search(r'name="execution"\s+value="([^"]+)"', html)
        if not salt_m or not exec_m:
            print("[ERROR] 登录页结构异常")
            return None

        salt, execution = salt_m.group(1), exec_m.group(1)
        if debug: print(f"  [4] salt={salt[:20]}... exec={execution[:20]}...")

        # Step 5: 提交登录
        enc = _encrypt_password(password, salt)
        form_action = re.search(r'<form[^>]+action="([^"]+)"', html)
        post_url = "https://ids.xmu.edu.cn" + form_action.group(1) if form_action else r3.url

        data = {
            "username": username,
            "password": enc,
            "captcha": '',
            "_eventId": "submit",
            "cllt": "userNameLogin",
            "dllt": "generalLogin",
            "lt": '',
            "execution": execution,
        }
        H["Referer"] = r3.url
        r5 = session.post(post_url, data=data, headers=H, allow_redirects=False)
        if debug: print(f"  [5] POST -> {r5.status_code}")

        if r5.status_code not in (302, 303):
            print(f"[ERROR] IDS 登录失败 (HTTP {r5.status_code})")
            return None

        # Step 6+: 跟随重定向链
        loc = r5.headers.get("Location", "")
        step = 6
        from urllib.parse import urlparse, parse_qs
        code = None
        for _ in range(10):
            if debug: print(f"  [{step}] -> {r.status_code if 'r' in dir() else '?'}")
            if "code=" in (loc or ""):
                parsed = urlparse(loc)
                code = parse_qs(parsed.query).get("code", [None])[0]
                if code:
                    break
            r = session.get(loc, headers=H, allow_redirects=False)
            if r.status_code in (302, 303):
                loc = r.headers.get("Location", "")
                step += 1
                continue
            if "code=" in (r.url or ""):
                parsed = urlparse(r.url)
                code = parse_qs(parsed.query).get("code", [None])[0]
                if code:
                    break
            step += 1

        if not code:
            print("[ERROR] 未获取到 authorization code")
            return None
        if debug: print(f"  [{step}] code={code[:30]}...")

        # 换 access_token
        r9 = session.post(TOKEN_URL, data={
            "client_id": "TronClassH5",
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": "https://c-mobile.xmu.edu.cn/identity-web-login-callback?_h5=true",
            "scope": "openid",
        }, headers=H)
        access_token = r9.json().get("access_token")
        if not access_token:
            print(f"[ERROR] Token 换取失败: {r9.text[:200]}")
            return None
        if debug: print(f"  [token] access_token={access_token[:30]}...")

        # 登录 TronClass
        r10 = session.post(LOGIN_API, json={"access_token": access_token, "org_id": 1})
        if r10.status_code == 200:
            return session
        print(f"[ERROR] TronClass 最终登录失败: {r10.text[:200]}")
        return None

    except Exception as e:
        print(f"[ERROR] 登录异常: {e}")
        import traceback
        traceback.print_exc()
        return None


# ── 公开 API ──────────────────────────────────────────────────────

def _login_via_box_cas(username: str, password: str) -> Optional[requests.Session]:
    """通过 Box CAS 登录获取 CASTGC，再 SSO 到 TronClass。

    XMU Box 的 CAS service URL 不触发验证码，登录成功后 CASTGC
    可用于全平台 SSO，从而绕过 Keycloak OIDC 的 needCaptcha 限制。
    """
    from urllib.parse import urlparse, parse_qs

    try:
        session = requests.Session()
        H = {**HEADERS}

        # Step 1: 导航到 Box → 被重定向到 CAS 登录页
        url = "https://box.xmu.edu.cn/"
        for _ in range(5):
            r = session.get(url, headers=H, allow_redirects=False)
            if r.status_code in (301, 302, 303, 307, 308):
                loc = r.headers.get("Location", "")
                if not loc:
                    break
                if loc.startswith("/"):
                    loc = f"https://{urlparse(r.url).netloc}{loc}"
                url = loc
            else:
                break

        if "ids.xmu.edu.cn" not in url:
            return None

        # Step 2: 获取 CAS 登录页，提取表单字段
        r = session.get(url, headers=H)
        html = r.text

        salt_m = re.search(r'id="pwdEncryptSalt"\s+value="([^"]+)"', html)
        exec_m = re.search(r'name="execution"\s+value="([^"]+)"', html)
        lt_m = re.search(r'name="lt"\s+value="([^"]*)"', html)

        if not salt_m or not exec_m:
            return None

        salt = salt_m.group(1)
        execution = exec_m.group(1)
        lt = lt_m.group(1) if lt_m else ""

        # Step 3: 提交登录表单
        enc = _encrypt_password(password, salt)
        query_params = {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}

        data = {
            "username": username, "password": enc, "captcha": "",
            "_eventId": "submit", "cllt": "userNameLogin",
            "dllt": "generalLogin", "lt": lt, "execution": execution,
        }
        cookies = {
            "org.springframework.web.servlet.i18n.CookieLocaleResolver.LOCALE": "zh_CN",
        }

        r = session.post(
            "https://ids.xmu.edu.cn/authserver/login",
            data=data, cookies=cookies, params=query_params,
            headers=H, allow_redirects=False,
        )

        if r.status_code != 302:
            return None

        # Step 4: 跟随重定向回到 Box（CASTGC 已在 session 中）
        url = r.headers["Location"]
        for _ in range(15):
            r = session.get(url, headers=H, allow_redirects=False)
            if r.status_code in (301, 302, 303, 307, 308):
                loc = r.headers.get("Location", "")
                if not loc:
                    break
                if loc.startswith("/"):
                    loc = f"https://{urlparse(r.url).netloc}{loc}"
                url = loc
            else:
                break

        # Step 5: CASTGC SSO → TronClass
        url = "https://lnt.xmu.edu.cn/login"
        for _ in range(15):
            r = session.get(url, headers=H, allow_redirects=False)
            if "lnt.xmu.edu.cn" in (r.url or "") and r.status_code == 200:
                break
            if r.status_code in (301, 302, 303, 307, 308):
                loc = r.headers.get("Location", "")
                if not loc:
                    break
                if loc.startswith("/"):
                    loc = f"https://{urlparse(r.url).netloc}{loc}"
                url = loc
            else:
                break

        # 验证 TronClass 登录
        if _verify_session(session):
            return session
        return None

    except Exception:
        return None


def create_session(username: str, password: str, debug: bool = False) -> Optional[requests.Session]:
    """
    获取 TronClass Session，四层策略：
    1. xmu_rollcall 的 Cookie 缓存（最优先）
    2. 本项目自己的 Cookie 缓存
    3. Box CAS 登录 → CASTGC SSO 到 TronClass（绕过 Keycloak 验证码）
    4. 传统 OIDC 登录（可能需要验证码）
    """
    _clear_proxy()

    # 策略 1: 从 xmu_rollcall 恢复
    session = _load_xmu_rollcall_cookies()
    if session:
        name = _verify_session(session)
        print(f"[TronClass] 从 xmu_rollcall Cookie 恢复 ({name})")
        _save_cookies(session)  # 同步到本项目缓存
        return session

    # 策略 2: 本项目 Cookie
    session = _load_local_cookies()
    if session:
        name = _verify_session(session)
        print(f"[TronClass] Cookie 缓存有效 ({name})")
        return session

    # 策略 3: Box CAS → CASTGC SSO（最可靠，绕过 OIDC 验证码）
    print("[TronClass] Cookie 已过期，通过 Box CAS 重新登录...")
    session = _login_via_box_cas(username, password)
    if session:
        _save_cookies(session)
        print("[TronClass] Box CAS SSO 登录成功，Cookie 已缓存")
        return session

    # 策略 4: 传统 OIDC 登录（可能因验证码失败）
    print("[TronClass] Box CAS 失败，回退到 OIDC 登录...")
    session = _login_tronclass(username, password, debug=debug)
    if session:
        _save_cookies(session)
        print("[TronClass] OIDC 登录成功，Cookie 已缓存")
    return session


def fetch_todos(session: requests.Session) -> list[dict]:
    resp = session.get(f"{BASE_URL}/api/todos", headers=HEADERS)
    resp.raise_for_status()
    return resp.json().get("todo_list", [])


def fetch_courses(session: requests.Session) -> list[dict]:
    resp = session.get(f"{BASE_URL}/api/my-courses", headers=HEADERS)
    resp.raise_for_status()
    return resp.json().get("courses", [])


def filter_active_todos(todos: list[dict]) -> list[dict]:
    relevant_types = {"homework", "questionnaire", "exam", "exercise"}
    result = []
    for t in todos:
        if t.get("is_locked", False):
            continue
        if t.get("end_time") is None:
            continue
        if t.get("type") not in relevant_types:
            continue
        result.append(t)
    return result
