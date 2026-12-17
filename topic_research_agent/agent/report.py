from __future__ import annotations

from typing import List, Optional

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, HttpUrl

from .analyzer import ResearchCorpus


class SourceRef(BaseModel):
    title: str
    url: HttpUrl


class Finding(BaseModel):
    statement: str
    citations: List[HttpUrl] = Field(..., description="URLs supporting the statement (must be from sources)")


class TopicResearchReport(BaseModel):
    topic: str
    summary: str
    key_findings: List[Finding]
    recurring_themes_or_problems: List[Finding]
    disagreements_or_controversies: List[Finding]
    recommendations: List[Finding]
    sources: List[SourceRef]
    insufficiency_notes: Optional[str] = None


class ReportWriter:
    def __init__(self, llm: ChatOpenAI):
        self.llm = llm.with_structured_output(TopicResearchReport)

    def write(self, corpus: ResearchCorpus) -> TopicResearchReport:
        if not corpus.sources or not corpus.evidence:
            return TopicResearchReport(
                topic=corpus.topic,
                summary="Insufficient information collected from public sources to produce a grounded report.",
                key_findings=[],
                recurring_themes_or_problems=[],
                disagreements_or_controversies=[],
                recommendations=[],
                sources=[SourceRef(title=s.title, url=s.url) for s in corpus.sources],
                insufficiency_notes="No evidence items with verifiable quotes were extracted. Try expanding the topic or increasing sources.",
            )

        allowed_urls = [str(s.url) for s in corpus.sources]

        prompt = (
            "Write a structured analytical report grounded ONLY in the provided evidence items.\n"
            "Hard rules:\n"
            "- Do NOT add facts not supported by evidence.\n"
            "- Every finding/recommendation must include citations (URLs) chosen from allowed URLs.\n"
            "- If there is not enough evidence for a section, keep it empty and explain insufficiency_notes.\n\n"
            f"TOPIC: {corpus.topic}\n\n"
            f"ALLOWED_URLS:\n{allowed_urls}\n\n"
            "SOURCES:\n"
            + "\n".join([f"- {s.title} ({s.url})" for s in corpus.sources])
            + "\n\n"
            "EVIDENCE_ITEMS (claim + verbatim quote + url):\n"
            + "\n".join([f"- CLAIM: {e.claim}\n  QUOTE: {e.quote}\n  URL: {e.url}\n" for e in corpus.evidence])
        )

        report = self.llm.invoke(prompt)

        allowed = set(allowed_urls)

        def _filter_citations(items: List[Finding]) -> List[Finding]:
            out: List[Finding] = []
            for it in items:
                cites = [c for c in it.citations if str(c) in allowed]
                if cites:
                    out.append(Finding(statement=it.statement.strip(), citations=cites))
            return out

        return TopicResearchReport(
            topic=report.topic,
            summary=report.summary.strip(),
            key_findings=_filter_citations(report.key_findings),
            recurring_themes_or_problems=_filter_citations(report.recurring_themes_or_problems),
            disagreements_or_controversies=_filter_citations(report.disagreements_or_controversies),
            recommendations=_filter_citations(report.recommendations),
            sources=report.sources,
            insufficiency_notes=report.insufficiency_notes,
        )
