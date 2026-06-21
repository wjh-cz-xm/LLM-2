"""
文件内容提取器
=============
支持 PDF / DOCX / TXT / 代码 / 图片(OCR) / CSV / Markdown
独立使用或作为模块导入。

用法:
    python file_reader.py report.pdf          # 打印提取的文本
    python file_reader.py photo.png           # 通过 SiliconFlow Vision OCR

API 集成:
    from file_reader import read_file
    text = read_file("document.pdf")
"""
import os
import sys
import base64
import json
import io
import csv as csv_mod
from pathlib import Path
from typing import Optional

# ── 清理代理 ──────────────────────────────────────────────
for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(k, None)

# ── 文件类型映射 ──────────────────────────────────────────
TEXT_EXTENSIONS = {
    ".txt", ".py", ".js", ".ts", ".jsx", ".tsx", ".html", ".htm",
    ".css", ".scss", ".less", ".json", ".xml", ".yaml", ".yml",
    ".toml", ".ini", ".cfg", ".conf", ".log", ".sh", ".bat", ".ps1",
    ".java", ".c", ".cpp", ".h", ".hpp", ".rs", ".go", ".rb",
    ".php", ".sql", ".r", ".m", ".swift", ".kt", ".md", ".rst",
    ".tex", ".svg",
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tiff"}


def _read_pdf(path: str) -> str:
    import PyPDF2
    text_parts = []
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for i, page in enumerate(reader.pages):
            t = page.extract_text()
            if t:
                text_parts.append(f"[第{i+1}页]\n{t}")
    return "\n\n".join(text_parts) if text_parts else "[PDF 无文本内容]"


def _read_docx(path: str) -> str:
    from docx import Document
    doc = Document(path)
    text_parts = []
    for p in doc.paragraphs:
        if p.text.strip():
            text_parts.append(p.text)
    # Also extract tables
    for table in doc.tables:
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            rows.append(" | ".join(cells))
        text_parts.append("\n".join(rows))
    return "\n\n".join(text_parts) if text_parts else "[DOCX 无文本内容]"


def _read_csv(path: str) -> str:
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        reader = csv_mod.reader(f)
        rows = list(reader)
    if not rows:
        return "[CSV 空文件]"
    # Format as table-like text for LLM readability
    lines = []
    for row in rows:
        lines.append(" | ".join(row))
    return "\n".join(lines)


def _read_image(path: str) -> str:
    """通过 LiteLLM 路由的 GLM-4.6V-Flash 视觉模型做 OCR / 图片描述"""
    api_key = os.environ.get("LITELLM_MASTER_KEY", "")
    if not api_key:
        return "[图片 OCR 失败: 未设置 LITELLM_MASTER_KEY]"

    # Read and base64 encode
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()

    ext = Path(path).suffix.lower().lstrip(".")
    mime_map = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "gif": "gif", "bmp": "bmp", "webp": "webp"}
    mime = mime_map.get(ext, "png")
    data_url = f"data:image/{mime};base64,{b64}"

    import urllib.request
    body = json.dumps({
        "model": "glm-4.6v-flash",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": "请提取这张图片中的所有文字内容。如果有表格，保持表格结构。只输出文字内容，不要解释。"},
            ]
        }],
        "max_tokens": 4096,
        "stream": False,
    }).encode()

    req = urllib.request.Request(
        "http://127.0.0.1:4000/v1/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    try:
        resp = urllib.request.urlopen(req, timeout=60)
        data = json.loads(resp.read())
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        return content or "[图片 OCR 无结果]"
    except Exception as e:
        return f"[图片 OCR 失败: {e}]"


def _read_markdown(path: str) -> str:
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        return f.read()


def read_file(path: str) -> str:
    """读取文件内容，根据扩展名选择解析器。

    Returns:
        str: 提取的文本内容
    """
    p = Path(path)
    if not p.exists():
        return f"[文件不存在: {path}]"

    ext = p.suffix.lower()

    if ext == ".pdf":
        return _read_pdf(str(p))
    elif ext == ".docx":
        return _read_docx(str(p))
    elif ext == ".csv":
        return _read_csv(str(p))
    elif ext in IMAGE_EXTENSIONS:
        return _read_image(str(p))
    elif ext in TEXT_EXTENSIONS or ext == ".md":
        return _read_markdown(str(p))
    else:
        # Fallback: try as text
        try:
            with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
                content = f.read(1_000_000)  # 1MB limit
                return content
        except Exception:
            return f"[不支持的文件类型: {ext}]"


def read_file_bytes(filename: str, data: bytes) -> str:
    """从字节流读取文件内容（用于 API 上传）。

    Args:
        filename: 原始文件名（用于判断扩展名）
        data: 文件字节流

    Returns:
        str: 提取的文本内容
    """
    p = Path(filename)
    ext = p.suffix.lower()

    if ext == ".pdf":
        import PyPDF2
        text_parts = []
        reader = PyPDF2.PdfReader(io.BytesIO(data))
        for i, page in enumerate(reader.pages):
            t = page.extract_text()
            if t:
                text_parts.append(f"[第{i+1}页]\n{t}")
        return "\n\n".join(text_parts) if text_parts else "[PDF 无文本内容]"

    elif ext == ".docx":
        from docx import Document
        doc = Document(io.BytesIO(data))
        text_parts = []
        for p in doc.paragraphs:
            if p.text.strip():
                text_parts.append(p.text)
        for table in doc.tables:
            rows = []
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                rows.append(" | ".join(cells))
            text_parts.append("\n".join(rows))
        return "\n\n".join(text_parts) if text_parts else "[DOCX 无文本内容]"

    elif ext == ".csv":
        text = data.decode("utf-8-sig", errors="replace")
        reader = csv_mod.reader(io.StringIO(text))
        rows = list(reader)
        if not rows:
            return "[CSV 空文件]"
        return "\n".join(" | ".join(row) for row in rows)

    elif ext in IMAGE_EXTENSIONS:
        # Save to temp file for image reading
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        result = _read_image(tmp_path)
        os.unlink(tmp_path)
        return result

    else:
        # Try text
        try:
            return data.decode("utf-8-sig", errors="replace")
        except Exception:
            return f"[不支持的文件类型: {ext}]"


# ── CLI ───────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python file_reader.py <文件路径>")
        print("支持: PDF, DOCX, TXT, 代码, CSV, 图片(OCR)")
        sys.exit(1)

    filepath = sys.argv[1]
    result = read_file(filepath)
    print(result)
    print(f"\n--- 共 {len(result)} 字符 ---")
