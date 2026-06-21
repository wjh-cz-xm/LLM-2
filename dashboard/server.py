"""
LiteLLM Dashboard — 三合一 Web 管理面板
========================================
管理 3 个子进程（LiteLLM :4000 / XiaoDong :8800 / XMU Box :8801）
提供实时日志、模型列表（能力从 models.yaml 读取）、动态别名、聊天测试、文件解析。

启动: uvicorn server:app --host 127.0.0.1 --port 5000
"""
import asyncio
import json
import os
import sys
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx
import yaml
from fastapi import FastAPI, HTTPException, Request, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

# Bypass system HTTP proxy for localhost connections
os.environ.setdefault("no_proxy", "127.0.0.1,localhost,.local")
os.environ.pop("HTTP_PROXY", None)
os.environ.pop("HTTPS_PROXY", None)
os.environ.pop("http_proxy", None)
os.environ.pop("https_proxy", None)

# ── Constants ────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent  # D:\LLM-2
DASH_DIR = Path(__file__).resolve().parent         # D:\LLM-2\dashboard
sys.path.insert(0, str(DASH_DIR))
from file_reader import read_file_bytes  # noqa: E402

ALIASES_FILE = DASH_DIR / "aliases.json"
INDEX_FILE = DASH_DIR / "index.html"
MODELS_FILE = BASE_DIR / "models.yaml"

LITELLM_PORT = 4000
XIAODONG_PORT = 8800
XMU_BOX_PORT = 8801
DASH_PORT = 5000

LITELLM_MASTER_KEY = os.environ.get("LITELLM_MASTER_KEY", "changeme")
LITELLM_URL = f"http://127.0.0.1:{LITELLM_PORT}"

MAX_LOG_LINES = 1000
HEALTH_INTERVAL = 10


# ── 单一数据源：从 models.yaml 读能力 ────────────────────
def load_model_defs() -> dict:
    """读取 models.yaml，返回 {name: {"capabilities": {...}, "model": litellm.model}}"""
    if not MODELS_FILE.exists():
        return {}
    with open(MODELS_FILE, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    result = {}
    for m in data.get("models", []):
        name = m.get("name", "")
        if not name:
            continue
        caps = m.get("capabilities", {}) or {}
        litellm = m.get("litellm", {}) or {}
        result[name] = {
            "capabilities": caps,
            "model": litellm.get("model", name),
        }
    return result


def _infer_provider(model_id: str) -> str:
    if model_id.startswith("sf-"):
        return "SiliconFlow"
    if model_id.startswith("or-"):
        return "OpenRouter"
    if model_id.startswith("xmu-"):
        return "XMUBox"
    if model_id.startswith("mimo"):
        return "XiaomiMiMo"
    if model_id.startswith("baidu-"):
        return "BaiduAI"
    if model_id.startswith("xiaodong"):
        return "XiaoDong"
    if model_id.startswith("glm-"):
        return "ZhipuAI"
    if model_id.startswith("deepseek-"):
        return "DeepSeek"
    return "Unknown"


# ── Process Manager ──────────────────────────────────────
class ProcessInfo:
    def __init__(self, name: str, port: int):
        self.name = name
        self.port = port
        self.process: Optional[asyncio.subprocess.Process] = None
        self.started_at: Optional[float] = None
        self.alive = False
        self.log_buffer: deque = deque(maxlen=MAX_LOG_LINES)
        self.log_queue: asyncio.Queue = asyncio.Queue()
        self.exit_code: Optional[int] = None


class ProcessManager:
    def __init__(self):
        self.processes: dict[str, ProcessInfo] = {
            "litellm":  ProcessInfo("litellm",  LITELLM_PORT),
            "xiaodong": ProcessInfo("xiaodong", XIAODONG_PORT),
            "xmu-box":  ProcessInfo("xmu-box",  XMU_BOX_PORT),
        }
        self._tasks: list[asyncio.Task] = []
        self._shutdown = False

    def _add_log(self, name: str, level: str, text: str):
        entry = {"ts": time.time(), "level": level, "text": text}
        proc = self.processes[name]
        proc.log_buffer.append(entry)
        try:
            proc.log_queue.put_nowait(entry)
        except asyncio.QueueFull:
            pass

    def _make_env(self) -> dict:
        """Build environment dict for subprocesses, inheriting current process env."""
        env = os.environ.copy()
        env.setdefault("PYTHONUTF8", "1")
        env.setdefault("PYTHONIOENCODING", "utf-8")
        return env

    async def start_process(self, name: str):
        proc = self.processes[name]
        if proc.process and proc.process.returncode is None:
            return  # already running

        subprocess_env = self._make_env()

        if name == "litellm":
            cmd = [
                "litellm",
                "--config", str(BASE_DIR / "config.yaml"),
                "--port", str(LITELLM_PORT),
            ]
            cwd = str(BASE_DIR)
        elif name == "xiaodong":
            cmd = [
                sys.executable, "server.py",
                "--port", str(XIAODONG_PORT),
            ]
            cwd = str(BASE_DIR / "services" / "xiaodong")
        elif name == "xmu-box":
            cmd = [
                sys.executable, "server.py",
                "--port", str(XMU_BOX_PORT),
            ]
            cwd = str(BASE_DIR / "services" / "xmu_box")
        else:
            return

        self._add_log(name, "info", f"[dashboard] Starting: {' '.join(cmd)}")
        self._add_log(name, "info", f"[dashboard] Working directory: {cwd}")

        try:
            p = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=cwd,
                env=subprocess_env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            proc.process = p
            proc.started_at = time.time()
            proc.alive = True
            proc.exit_code = None
            self._add_log(name, "info", f"[dashboard] Process started (PID: {p.pid})")

            t1 = asyncio.create_task(self._read_stream(name, p.stdout, "stdout"))
            t2 = asyncio.create_task(self._read_stream(name, p.stderr, "stderr"))
            t3 = asyncio.create_task(self._wait_exit(name, p))
            self._tasks.extend([t1, t2, t3])

        except Exception as e:
            self._add_log(name, "error", f"[dashboard] Failed to start: {e}")
            proc.alive = False

    async def _read_stream(self, name: str, stream, tag: str):
        while not self._shutdown:
            try:
                line = await asyncio.wait_for(stream.readline(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            if not line:
                break
            text = line.decode("utf-8", errors="replace").rstrip("\n").rstrip("\r")
            if not text.strip():
                continue
            level = "warn" if any(w in text.lower() for w in ("warn", "warning")) else \
                    "error" if any(w in text.lower() for w in ("error", "traceback", "exception", "fatal")) else "info"
            self._add_log(name, level, text)

    async def _wait_exit(self, name: str, p: asyncio.subprocess.Process):
        code = await p.wait()
        proc = self.processes[name]
        proc.alive = False
        proc.exit_code = code
        self._add_log(name, "warn" if code == 0 else "error",
                      f"[dashboard] Process exited with code {code}")

    async def stop_process(self, name: str):
        proc = self.processes[name]
        if not proc.process or proc.process.returncode is not None:
            proc.alive = False
            return
        self._add_log(name, "info", f"[dashboard] Stopping process...")
        try:
            proc.process.terminate()
            try:
                await asyncio.wait_for(proc.process.wait(), timeout=5)
            except asyncio.TimeoutError:
                proc.process.kill()
                await proc.process.wait()
        except Exception as e:
            self._add_log(name, "error", f"[dashboard] Stop error: {e}")
        proc.alive = False

    async def restart_process(self, name: str):
        await self.stop_process(name)
        await asyncio.sleep(1)
        await self.start_process(name)

    async def health_check_loop(self):
        """定期 TCP 端口探活：进程退出或端口无响应则标记离线"""
        while not self._shutdown:
            await asyncio.sleep(HEALTH_INTERVAL)
            for name, proc in self.processes.items():
                if proc.process and proc.process.returncode is not None:
                    if proc.alive:
                        proc.alive = False
                    continue
                if not proc.alive:
                    continue
                try:
                    reader, writer = await asyncio.wait_for(
                        asyncio.open_connection("127.0.0.1", proc.port), timeout=3)
                    writer.close()
                    await writer.wait_closed()
                except Exception:
                    if proc.alive:
                        proc.alive = False
                        self._add_log(name, "warn",
                                      f"[dashboard] port {proc.port} not responding, marked offline")

    async def startup_all(self):
        """按顺序启动所有服务"""
        self._shutdown = False

        # 1. LiteLLM first
        await self.start_process("litellm")

        # 2. Wait for LiteLLM to be ready
        for i in range(60):
            await asyncio.sleep(1)
            try:
                async with httpx.AsyncClient() as c:
                    await c.get(f"{LITELLM_URL}/health", timeout=3)
                break
            except Exception:
                if i == 59:
                    self._add_log("litellm", "warn", "[dashboard] LiteLLM startup timeout — continuing anyway")
                continue

        # 3. XiaoDong + XMU Box in parallel
        await asyncio.gather(
            self.start_process("xiaodong"),
            self.start_process("xmu-box"),
        )

        self._tasks.append(asyncio.create_task(self.health_check_loop()))

    async def shutdown_all(self):
        self._shutdown = True
        for name in self.processes:
            await self.stop_process(name)
        for t in self._tasks:
            if not t.done():
                t.cancel()
        self._tasks.clear()

    def get_status(self) -> list[dict]:
        results = []
        for name, proc in self.processes.items():
            uptime = time.time() - proc.started_at if proc.started_at else 0
            results.append({
                "name": name,
                "port": proc.port,
                "alive": proc.alive,
                "pid": proc.process.pid if proc.process else None,
                "uptime_seconds": int(uptime) if proc.alive else 0,
                "exit_code": proc.exit_code,
                "log_lines": len(proc.log_buffer),
            })
        return results

    def get_log_history(self, name: str) -> list[dict]:
        proc = self.processes.get(name)
        if not proc:
            return []
        return list(proc.log_buffer)


# ── Global State ─────────────────────────────────────────
manager = ProcessManager()
aliases: dict[str, str] = {}
httpx_client: Optional[httpx.AsyncClient] = None


# ── Alias Persistence ────────────────────────────────────
def load_aliases():
    global aliases
    if ALIASES_FILE.exists():
        try:
            aliases = json.loads(ALIASES_FILE.read_text(encoding="utf-8"))
        except Exception:
            aliases = {}
    else:
        aliases = {}
        save_aliases()


def save_aliases():
    ALIASES_FILE.write_text(json.dumps(aliases, ensure_ascii=False, indent=2), encoding="utf-8")


# ── FastAPI App ──────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global httpx_client
    load_aliases()
    httpx_client = httpx.AsyncClient(timeout=120)
    await manager.startup_all()
    yield
    await manager.shutdown_all()
    await httpx_client.aclose()
    save_aliases()


app = FastAPI(title="LiteLLM Dashboard", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic Models ──────────────────────────────────────
class ChatMessage(BaseModel):
    role: str
    content: object  # str for text, list for multimodal


class ChatRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    stream: bool = True


class AliasRequest(BaseModel):
    name: str
    target: str


# ── Static ───────────────────────────────────────────────
@app.get("/")
async def index():
    if INDEX_FILE.exists():
        return HTMLResponse(INDEX_FILE.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>index.html not found</h1>", status_code=404)


# ── Process Routes ───────────────────────────────────────
@app.get("/api/processes")
async def list_processes():
    return manager.get_status()


@app.post("/api/processes/restart/{name}")
async def restart_process(name: str):
    if name not in manager.processes:
        raise HTTPException(404, f"Unknown process: {name}")
    asyncio.create_task(manager.restart_process(name))
    return {"status": "ok", "message": f"Restarting {name}..."}


# ── Log Routes (SSE) ─────────────────────────────────────
@app.get("/api/logs/{name}")
async def stream_logs(name: str, request: Request):
    if name not in manager.processes:
        raise HTTPException(404, f"Unknown process: {name}")

    async def event_stream():
        for entry in manager.get_log_history(name):
            ts = datetime.fromtimestamp(entry["ts"]).strftime("%H:%M:%S")
            data = json.dumps({"ts": ts, "level": entry["level"], "text": entry["text"]}, ensure_ascii=False)
            yield f"data: {data}\n\n"

        queue = manager.processes[name].log_queue
        while True:
            if await request.is_disconnected():
                break
            try:
                entry = await asyncio.wait_for(queue.get(), timeout=2)
                ts = datetime.fromtimestamp(entry["ts"]).strftime("%H:%M:%S")
                data = json.dumps({"ts": ts, "level": entry["level"], "text": entry["text"]}, ensure_ascii=False)
                yield f"data: {data}\n\n"
            except asyncio.TimeoutError:
                yield f": keepalive\n\n"
            except Exception:
                break

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Model Routes ─────────────────────────────────────────
async def fetch_litellm_models() -> list[dict]:
    """Request LiteLLM /v1/models and merge with capabilities from models.yaml."""
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(
                f"{LITELLM_URL}/v1/models",
                headers={"Authorization": f"Bearer {LITELLM_MASTER_KEY}"},
            )
        if resp.status_code != 200:
            print(f"[dashboard] LiteLLM /v1/models returned {resp.status_code}", flush=True)
            return []
        raw = resp.json()
        model_defs = load_model_defs()
        models = []
        seen = set()
        for m in raw.get("data", []):
            mid = m.get("id", "")
            if mid in seen:
                continue
            seen.add(mid)
            defs = model_defs.get(mid, {})
            caps = defs.get("capabilities", {})
            provider = caps.get("provider", _infer_provider(mid))
            models.append({
                "id": mid,
                "provider": provider,
                "real_model": defs.get("model", mid),
                "tools": caps.get("tools", False),
                "vision": caps.get("vision", False),
                "thinking": caps.get("thinking", False),
                "search": caps.get("search", False),
                "online": True,
            })
        return models
    except Exception as e:
        print(f"[dashboard] fetch_litellm_models error: {e}", flush=True)
        return []


@app.get("/api/models")
async def list_models():
    litellm_models = await fetch_litellm_models()

    # Add dynamic aliases as extra model entries
    model_defs = load_model_defs()
    for alias_name, target in aliases.items():
        defs = model_defs.get(target, {})
        caps = defs.get("capabilities", {})
        litellm_models.append({
            "id": alias_name,
            "provider": f"ALIAS -> {caps.get('provider', _infer_provider(target))}",
            "real_model": target,
            "tools": caps.get("tools", False),
            "vision": caps.get("vision", False),
            "thinking": caps.get("thinking", False),
            "search": caps.get("search", False),
            "online": True,
            "is_alias": True,
        })

    return litellm_models


@app.post("/api/models/refresh")
async def refresh_models():
    models = await fetch_litellm_models()
    return {"count": len(models), "models": models}


# ── Model Probing (real availability test) ────────────────
model_test_results: dict[str, dict] = {}
_test_lock = asyncio.Lock()


async def _probe_model(model_id: str) -> dict:
    """Send a minimal chat request to test if the model is actually reachable."""
    import time as _time
    real_model = aliases.get(model_id, model_id)  # resolve dynamic alias
    try:
        body = {
            "model": real_model,
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 5,
            "stream": False,
        }
        t0 = _time.monotonic()
        async with httpx.AsyncClient(timeout=15) as c:
            resp = await c.post(
                f"{LITELLM_URL}/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {LITELLM_MASTER_KEY}",
                    "Content-Type": "application/json",
                },
                json=body,
            )
        latency = int((_time.monotonic() - t0) * 1000)
        if resp.status_code == 200:
            return {"status": "ok", "latency_ms": latency, "error": None}
        else:
            err = resp.text[:200] if resp.text else f"HTTP {resp.status_code}"
            return {"status": "fail", "latency_ms": latency, "error": err}
    except Exception as e:
        return {"status": "fail", "latency_ms": 0, "error": str(e)[:200]}


@app.post("/api/models/test")
async def test_all_models():
    """Probe all models for real availability. Runs async, non-blocking."""
    if _test_lock.locked():
        return {"status": "already_testing"}

    async def _run_all():
        async with _test_lock:
            models = await fetch_litellm_models()
            model_ids = [m["id"] for m in models if not m.get("is_alias")]
            for a in aliases:
                if a not in model_ids:
                    model_ids.append(a)

            for mid in model_ids:
                model_test_results[mid] = {"status": "testing", "latency_ms": 0, "error": None}

            sem = asyncio.Semaphore(5)

            async def probe_with_sem(mid):
                async with sem:
                    result = await _probe_model(mid)
                    model_test_results[mid] = result

            await asyncio.gather(*[probe_with_sem(mid) for mid in model_ids])

    asyncio.create_task(_run_all())
    return {"status": "started"}


@app.get("/api/models/test")
async def get_test_results():
    return model_test_results


@app.post("/api/models/test/{model_id}")
async def test_single_model(model_id: str):
    """Probe a single model."""
    model_test_results[model_id] = {"status": "testing", "latency_ms": 0, "error": None}
    result = await _probe_model(model_id)
    model_test_results[model_id] = result
    return result


# ── Alias Routes ─────────────────────────────────────────
@app.get("/api/aliases")
async def list_aliases():
    return {name: target for name, target in aliases.items()}


@app.post("/api/aliases")
async def create_or_update_alias(req: AliasRequest):
    if not req.name or not req.name.strip():
        raise HTTPException(400, "Alias name required")
    if not req.target or not req.target.strip():
        raise HTTPException(400, "Target model required")
    aliases[req.name.strip()] = req.target.strip()
    save_aliases()
    return {"status": "ok", "aliases": dict(aliases)}


@app.delete("/api/aliases/{name}")
async def delete_alias(name: str):
    if name in aliases:
        del aliases[name]
        save_aliases()
    return {"status": "ok", "aliases": dict(aliases)}


# ── Chat Routes ──────────────────────────────────────────
def resolve_model(model_name: str) -> str:
    """Resolve alias -> real model name. If not an alias, return as-is."""
    return aliases.get(model_name, model_name)


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """Chat with alias resolution + LiteLLM proxy."""
    real_model = resolve_model(req.model)

    body = {
        "model": real_model,
        "messages": [m.model_dump() for m in req.messages],
        "stream": req.stream,
    }

    if not req.stream:
        resp = await httpx_client.post(
            f"{LITELLM_URL}/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {LITELLM_MASTER_KEY}",
                "Content-Type": "application/json",
            },
            json=body,
        )
        if resp.status_code != 200:
            raise HTTPException(resp.status_code, detail=resp.text)
        return JSONResponse(resp.json())

    async def stream_proxy():
        async with httpx.AsyncClient(timeout=300) as client:
            async with client.stream(
                "POST",
                f"{LITELLM_URL}/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {LITELLM_MASTER_KEY}",
                    "Content-Type": "application/json",
                },
                json=body,
            ) as resp:
                if resp.status_code != 200:
                    content = await resp.aread()
                    yield f"data: {json.dumps({'error': content.decode()}, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"
                    return
                async for line in resp.aiter_lines():
                    if line:
                        yield f"{line}\n"
                    else:
                        yield "\n"

    return StreamingResponse(
        stream_proxy(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── OpenAI-Compatible Endpoint (for external agents) ─────
@app.post("/v1/chat/completions")
async def openai_chat_completions(req: Request):
    """OpenAI-compatible chat completions with alias resolution."""
    try:
        body = await req.json()
    except Exception:
        raise HTTPException(400, "Invalid JSON body")

    model_name = body.get("model", "")
    real_model = resolve_model(model_name)

    body["model"] = real_model
    stream = body.get("stream", False)

    headers = {
        "Authorization": f"Bearer {LITELLM_MASTER_KEY}",
        "Content-Type": "application/json",
    }

    auth_header = req.headers.get("Authorization")
    if auth_header and auth_header != "Bearer any":
        headers["Authorization"] = auth_header

    if not stream:
        resp = await httpx_client.post(
            f"{LITELLM_URL}/v1/chat/completions",
            headers=headers,
            json=body,
        )
        if resp.status_code != 200:
            raise HTTPException(resp.status_code, detail=resp.text)
        return JSONResponse(resp.json())

    async def stream_passthrough():
        async with httpx.AsyncClient(timeout=300) as client:
            async with client.stream(
                "POST",
                f"{LITELLM_URL}/v1/chat/completions",
                headers=headers,
                json=body,
            ) as resp:
                if resp.status_code != 200:
                    content = await resp.aread()
                    yield f"data: {json.dumps({'error': content.decode()}, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"
                    return
                async for line in resp.aiter_lines():
                    if line:
                        yield f"{line}\n"
                    else:
                        yield "\n"

    return StreamingResponse(
        stream_passthrough(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/v1/models")
async def openai_list_models():
    """OpenAI-compatible model list (includes dynamic aliases)."""
    litellm_models = await fetch_litellm_models()
    data = []
    seen = set()
    for m in litellm_models:
        mid = m["id"]
        if mid in seen:
            continue
        seen.add(mid)
        owned = "dashboard-alias" if m.get("is_alias") else m.get("provider", "unknown")
        data.append({"id": mid, "object": "model", "created": 0, "owned_by": owned})

    for alias_name in aliases:
        if alias_name not in seen:
            seen.add(alias_name)
            data.append({"id": alias_name, "object": "model", "created": 0, "owned_by": "dashboard-alias"})

    return {"object": "list", "data": data}


# ── File Reader ───────────────────────────────────────────
@app.post("/api/read-file")
async def read_uploaded_file(file: UploadFile = File(...)):
    """上传文件并提取文本内容。支持 PDF/DOCX/TXT/CSV/代码/图片(OCR)。"""
    if not file.filename:
        raise HTTPException(400, "文件名为空")

    ext = Path(file.filename).suffix.lower()
    allowed = {".pdf", ".docx", ".txt", ".csv", ".md",
               ".py", ".js", ".ts", ".html", ".json", ".yaml", ".toml",
               ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp",
               ".c", ".cpp", ".h", ".java", ".go", ".rs", ".rb",
               ".sh", ".bat", ".ps1", ".log", ".xml", ".sql", ".tex",
               ".css", ".scss", ".ini", ".cfg", ".rst", ".svg"}
    if ext not in allowed:
        raise HTTPException(400, f"不支持的文件类型: {ext}")

    try:
        data = await file.read()
        text = read_file_bytes(file.filename, data)
        return {
            "filename": file.filename,
            "size": len(data),
            "ext": ext,
            "text": text,
            "text_length": len(text),
        }
    except Exception as e:
        raise HTTPException(500, f"文件解析失败: {e}")


# ── Entry Point ──────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=DASH_PORT, log_level="info")
