from __future__ import annotations

from typing import List

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class ResearchPlan(BaseModel):
    topic: str
    steps: List[str] = Field(..., description="High-level research steps")
    queries: List[str] = Field(..., description="Search queries to try")
    target_sources: int = Field(8, ge=4, le=15, description="Desired number of sources")
    max_search_calls: int = Field(6, ge=2, le=12, description="Max number of search tool calls")


class ResearchPlanner:
    def __init__(self, llm: ChatOpenAI):
        self.llm = llm.with_structured_output(ResearchPlan)

    def plan(self, topic: str) -> ResearchPlan:
        prompt = (
            "Create a concise web research plan for the topic.\n"
            "Return JSON only.\n"
            "Constraints:\n"
            "- Prefer high-quality sources (vendor docs, security advisories, reputable blogs, academic/standards).\n"
            "- Queries should be diverse (overview, risks, failure modes, mitigations, real incidents, best practices).\n"
            "- Avoid adding facts; just plan.\n\n"
            f"TOPIC: {topic}"
        )
        return self.llm.invoke(prompt)
