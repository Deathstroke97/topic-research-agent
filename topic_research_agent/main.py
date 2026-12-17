from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from topic_research_agent.agent import ResearchAnalyzer, ResearchPlanner, ReportWriter
from topic_research_agent.tools import jina_read, serp_search


def build_llm() -> ChatOpenAI:
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return ChatOpenAI(model=model, temperature=0)


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(prog="topic-research-agent")
    parser.add_argument("topic", type=str)
    parser.add_argument("--target-sources", type=int, default=8)
    parser.add_argument("--max-search-calls", type=int, default=6)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    llm = build_llm()

    planner = ResearchPlanner(llm)
    plan = planner.plan(args.topic)

    analyzer = ResearchAnalyzer(llm=llm, tools=[serp_search, jina_read])
    corpus = analyzer.run(
        topic=args.topic,
        suggested_queries=plan.queries,
        target_sources=args.target_sources,
        max_search_calls=args.max_search_calls,
    )

    writer = ReportWriter(llm)
    report = writer.write(corpus)

    payload: Dict[str, Any] = report.model_dump(mode="json")
    text = json.dumps(payload, ensure_ascii=False, indent=2)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
