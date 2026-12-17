from __future__ import annotations

from typing import Any, Dict

import requests
from langchain_core.tools import tool
from pydantic import BaseModel, Field, HttpUrl


class JinaReadInput(BaseModel):
    url: HttpUrl = Field(..., description="Web page URL to read via Jina Reader")
    max_chars: int = Field(24000, ge=2000, le=100000, description="Max characters to return")
    timeout_s: int = Field(30, ge=5, le=120, description="Request timeout seconds")


@tool("jina_read", args_schema=JinaReadInput)
def jina_read(url: str, max_chars: int = 24000, timeout_s: int = 30) -> Dict[str, Any]:
    reader_url = f"https://r.jina.ai/{url}"

    headers = {
        "User-Agent": "topic-research-agent/0.1 (+https://example.invalid)",
        "Accept": "text/plain",
    }

    r = requests.get(reader_url, headers=headers, timeout=timeout_s)
    r.raise_for_status()

    text = (r.text or "").strip()
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n\n[TRUNCATED]"

    return {
        "url": url,
        "reader_url": reader_url,
        "content": text,
        "content_length": len(text),
    }
