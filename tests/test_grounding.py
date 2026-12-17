"""Проверка защиты от выдумок. LLM заменена заглушкой, сеть и ключи не нужны."""

from topic_research_agent.agent.analyzer import (
    CollectedSource, EvidenceDraft, EvidenceItem, ResearchAnalyzer, ResearchCorpus, SourceEvidence,
)
from topic_research_agent.agent.report import Finding, ReportWriter, TopicResearchReport

URL = "https://example.com/article"
OTHER = "https://example.com/not-collected"
QUOTE = "The cache reduced median latency by forty percent."


class StubLLM:
    def __init__(self, result=None):
        self.result = result

    def bind_tools(self, tools):
        return self

    def with_structured_output(self, schema):
        return self

    def invoke(self, prompt):
        return self.result


def source():
    return CollectedSource(title="A", url=URL, query="q", content=QUOTE + " filler" * 40)


def test_quote_missing_from_page_is_dropped():
    draft = SourceEvidence(url=URL, items=[
        EvidenceDraft(claim="real", quote=QUOTE),
        EvidenceDraft(claim="invented", quote="This sentence is not on the page at all."),
    ])
    items = ResearchAnalyzer(StubLLM(draft), tools=[]).extract_evidence(source())
    assert [i.claim for i in items] == ["real"]


def test_finding_with_unknown_url_is_dropped():
    draft = TopicResearchReport(
        topic="t", summary="s",
        key_findings=[Finding(statement="ok", citations=[URL, OTHER]),
                      Finding(statement="bad", citations=[OTHER])],
        recurring_themes_or_problems=[], disagreements_or_controversies=[],
        recommendations=[], sources=[],
    )
    corpus = ResearchCorpus(topic="t", sources=[source()],
                            evidence=[EvidenceItem(claim="real", quote=QUOTE, url=URL)])
    report = ReportWriter(StubLLM(draft)).write(corpus)
    assert [f.statement for f in report.key_findings] == ["ok"]
    assert [str(c) for c in report.key_findings[0].citations] == [URL]


def test_no_evidence_means_no_findings():
    report = ReportWriter(StubLLM()).write(ResearchCorpus(topic="t", sources=[], evidence=[]))
    assert report.key_findings == []
    assert report.insufficiency_notes
