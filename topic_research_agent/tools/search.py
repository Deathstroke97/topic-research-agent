from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field
from serpapi import GoogleSearch


class SerpSearchInput(BaseModel):
    query: str = Field(..., description="Search query")
    num_results: int = Field(7, ge=1, le=10, description="Number of results to return (1-10)")
    engine: str = Field("google", description="SERP engine, typically 'google'")


@tool("serp_search", args_schema=SerpSearchInput)
def serp_search(query: str, num_results: int = 7, engine: str = "google") -> List[Dict[str, Any]]:
    api_key = os.getenv("SERP_API_KEY") or os.getenv("SERPAPI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing SERP_API_KEY (or SERPAPI_API_KEY) environment variable.")

    params: Dict[str, Any] = {
        "engine": engine,
        "q": query,
        "api_key": api_key,
        "num": num_results,
    }

    res = GoogleSearch(params).get_dict()
    organic = res.get("organic_results", []) or []

    out: List[Dict[str, Any]] = []
    for item in organic[:num_results]:
        url: Optional[str] = item.get("link")
        title: str = item.get("title") or ""
        snippet: str = item.get("snippet") or ""
        if not url:
            continue
        out.append(
            {
                "title": title.strip(),
                "url": url.strip(),
                "snippet": snippet.strip(),
                "position": item.get("position"),
                "source": "serpapi",
                "query": query,
            }
        )
    return out
