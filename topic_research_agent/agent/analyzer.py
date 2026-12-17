from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, HttpUrl, ValidationError


class CollectedSource(BaseModel):
    title: str
    url: HttpUrl
    query: str
    snippet: str = ""
    content: str = Field(..., min_length=200)


class CollectionResult(BaseModel):
    sources: List[CollectedSource]
    notes: str = ""


class EvidenceItem(BaseModel):
    claim: str = Field(..., description="A factual claim supported by the quote")
    quote: str = Field(..., min_length=20, description="A verbatim quote from the source content")
    url: HttpUrl


class EvidenceDraft(BaseModel):
    claim: str = Field(..., description="A factual claim supported by the quote")
    quote: str = Field(..., min_length=20, description="A verbatim quote from the source content")


class SourceEvidence(BaseModel):
    url: HttpUrl
    items: List[EvidenceDraft]


class ResearchCorpus(BaseModel):
    topic: str
    sources: List[CollectedSource]
    evidence: List[EvidenceItem]


def _extract_first_json_object(text: str) -> Optional[str]:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    return m.group(0) if m else None


def _dedupe_by_url(sources: List[CollectedSource]) -> List[CollectedSource]:
    seen = set()
    out: List[CollectedSource] = []
    for s in sources:
        u = str(s.url)
        if u in seen:
            continue
        seen.add(u)
        out.append(s)
    return out


class ResearchAnalyzer:
    def __init__(self, llm: ChatOpenAI, tools: Sequence[Any]):
        self.llm = llm
        self.tools = list(tools)
        self._tool_by_name = {t.name: t for t in self.tools}
        self._llm_with_tools = self.llm.bind_tools(self.tools)

        self._collector_system = (
            "You are a web research analyst agent.\n"
            "Use the available tools to gather high-quality public sources about the topic.\n"
            "Rules:\n"
            "- Prefer quality over quantity.\n"
            "- Avoid private/blocked resources.\n"
            "- Do not fabricate facts.\n"
            "- You must read pages (jina_read) before treating them as evidence.\n"
            "- Stop when you have enough diverse sources to cover the topic.\n"
            "- Return ONLY valid JSON matching the schema.\n"
        )

        self._evidence_llm = self.llm.with_structured_output(SourceEvidence)

    def _tool_calling_loop(self, messages: List[Any], max_iterations: int = 18) -> str:
        for _ in range(max_iterations):
            ai_msg = self._llm_with_tools.invoke(messages)
            messages.append(ai_msg)

            tool_calls = getattr(ai_msg, "tool_calls", None) or []
            if not tool_calls:
                return (ai_msg.content or "").strip()

            for tc in tool_calls:
                name = tc.get("name")
                tool_call_id = tc.get("id")
                args = tc.get("args") or {}

                tool = self._tool_by_name.get(name)
                if tool is None:
                    tool_result: Any = {"error": f"Unknown tool: {name}"}
                else:
                    try:
                        tool_result = tool.invoke(args)
                    except Exception as e:
                        tool_result = {"error": f"Tool execution failed: {type(e).__name__}: {e}"}

                messages.append(
                    ToolMessage(
                        content=json.dumps(tool_result, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                    )
                )

        return ""

    def collect_sources(
        self,
        topic: str,
        suggested_queries: List[str],
        target_sources: int,
        max_search_calls: int,
    ) -> List[CollectedSource]:
        input_text = (
            "TOPIC:\n"
            f"{topic}\n\n"
            "SUGGESTED_QUERIES:\n"
            f"{json.dumps(suggested_queries, ensure_ascii=False)}\n\n"
            "TASK:\n"
            "- Use serp_search for multiple queries (you may refine queries).\n"
            "- Pick results that look authoritative/relevant.\n"
            "- Use jina_read to fetch page content.\n"
            f"- Aim for about {target_sources} sources.\n"
            f"- Do not exceed about {max_search_calls} serp_search calls unless absolutely necessary.\n\n"
            "OUTPUT JSON SCHEMA:\n"
            "{\n"
            '  "sources": [\n'
            "    {\n"
            '      "title": "string",\n'
            '      "url": "https://...",\n'
            '      "query": "string",\n'
            '      "snippet": "string",\n'
            '      "content": "string"\n'
            "    }\n"
            "  ],\n"
            '  "notes": "short high-level note about coverage and gaps"\n'
            "}\n"
        )

        messages: List[Any] = [
            SystemMessage(content=self._collector_system),
            HumanMessage(content=input_text),
        ]
        raw = self._tool_calling_loop(messages=messages, max_iterations=18)
        json_blob = _extract_first_json_object(raw) or raw

        try:
            parsed = CollectionResult.model_validate_json(json_blob)
            sources = parsed.sources
        except ValidationError:
            fix_prompt = (
                "Your previous output was not valid JSON for the schema.\n"
                "Return ONLY corrected JSON for the schema, no prose.\n\n"
                f"PREVIOUS_OUTPUT:\n{raw}"
            )
            messages2: List[Any] = [
                SystemMessage(content=self._collector_system),
                HumanMessage(content=fix_prompt),
            ]
            raw2 = self._tool_calling_loop(messages=messages2, max_iterations=8)
            json_blob2 = _extract_first_json_object(raw2) or raw2
            parsed = CollectionResult.model_validate_json(json_blob2)
            sources = parsed.sources

        return _dedupe_by_url(sources)

    def extract_evidence(self, source: CollectedSource) -> List[EvidenceItem]:
        prompt = (
            "Extract evidence items from the source content.\n"
            "Rules:\n"
            "- Each item must be a factual claim supported by a verbatim quote.\n"
            "- The quote must appear EXACTLY in the provided content.\n"
            "- Avoid vague claims; prefer specific, actionable statements.\n"
            "- If content is too thin or irrelevant, return zero items.\n\n"
            f"URL: {source.url}\n"
            f"TITLE: {source.title}\n\n"
            "CONTENT:\n"
            f"{source.content}\n"
        )

        result = self._evidence_llm.invoke(prompt)

        items: List[EvidenceItem] = []
        content = source.content
        for it in result.items:
            if it.quote and it.quote in content:
                items.append(EvidenceItem(claim=it.claim.strip(), quote=it.quote.strip(), url=source.url))
        return items

    def run(self, topic: str, suggested_queries: List[str], target_sources: int = 8, max_search_calls: int = 6) -> ResearchCorpus:
        sources = self.collect_sources(
            topic=topic,
            suggested_queries=suggested_queries,
            target_sources=target_sources,
            max_search_calls=max_search_calls,
        )

        evidence: List[EvidenceItem] = []
        filtered_sources: List[CollectedSource] = []
        for s in sources:
            items = self.extract_evidence(s)
            if items:
                filtered_sources.append(s)
                evidence.extend(items)

        return ResearchCorpus(topic=topic, sources=filtered_sources, evidence=evidence)
