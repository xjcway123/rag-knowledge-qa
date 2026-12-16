"""文档加载：支持 PDF（保留页码）与 Markdown / 纯文本。"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from ..schema import Document

PAGE_MARK = re.compile(r"^\s*<!--\s*page:\s*(\d+)\s*-->\s*$", re.MULTILINE)


def _infer_type(name: str) -> tuple[str, str]:
    """从文件名推断文档类型与时效状态。"""
    stem = Path(name).stem
    if any(key in stem for key in ("已废止", "废止", "归档", "旧版")):
        return "archive", "superseded"
    if any(key in stem for key in ("摘要", "指引", "速览", "FAQ")):
        return "summary", "active"
    return "policy", "active"


def _title_of(text: str, fallback: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def load_pdf(path: Path) -> Document:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: list[tuple[int | None, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        text = text.strip()
        if text:
            pages.append((idx, text))
    full = "\n\n".join(f"<!-- page: {p} -->\n{t}" for p, t in pages)
    doc_id = path.stem
    doc_type, status = _infer_type(path.name)
    return Document(
        doc_id=doc_id,
        title=_title_of(full, doc_id),
        path=str(path),
        text=full,
        doc_type=doc_type,
        status=status,
        pages=pages,
    )


def load_text(path: Path) -> Document:
    text = path.read_text(encoding="utf-8", errors="ignore")
    doc_id = path.stem
    doc_type, status = _infer_type(path.name)
    return Document(
        doc_id=doc_id,
        title=_title_of(text, doc_id),
        path=str(path),
        text=text,
        doc_type=doc_type,
        status=status,
        pages=[(None, text)],
    )


SUPPORTED = {".pdf", ".md", ".markdown", ".txt"}


def load_documents(corpus_dir: str | Path) -> list[Document]:
    root = Path(corpus_dir)
    if not root.exists():
        raise FileNotFoundError(f"语料目录不存在：{root}")
    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED:
            continue
        docs.append(load_pdf(path) if path.suffix.lower() == ".pdf" else load_text(path))
    return docs


def save_upload(content: bytes, filename: str, target_dir: str | Path) -> Path:
    """把上传的字节流落到语料目录（Streamlit / FastAPI 共用）。"""
    root = Path(target_dir)
    root.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^\w\u4e00-\u9fa5\.\-（）()【】]", "_", filename)
    dest = root / safe
    dest.write_bytes(content)
    return dest


def corpus_fingerprint(corpus_dir: str | Path) -> str:
    """语料指纹（文件名 + 修改时间 + 大小）。换了文档就必须重建索引，否则检索会命中过期语料。"""
    root = Path(corpus_dir)
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            stat = path.stat()
            entries.append(f"{path.relative_to(root).as_posix()}|{int(stat.st_mtime)}|{stat.st_size}")
    digest = hashlib.sha1("\n".join(entries).encode("utf-8")).hexdigest()
    return digest[:16]
