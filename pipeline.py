"""ai-pipeline-builder — chain AI tasks sequentially or in parallel.

A Stage wraps a callable (often a Claude call). A Pipeline runs Stages in
order, threading each output into the next. ParallelStage fans out to several
stages and merges their results.
"""
from __future__ import annotations

import concurrent.futures as cf
import os
from dataclasses import dataclass, field
from typing import Any, Callable

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
MODEL = "claude-sonnet-4-20250514"
_client: Anthropic | None = None


def _c() -> Anthropic:
    global _client
    if _client is None:
        _client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _client


def llm(prompt_template: str, max_tokens: int = 1000) -> Callable[[Any], str]:
    """Build a stage function that formats `prompt_template` with the input
    (passed as {input}) and returns Claude's text response."""
    def _fn(data: Any) -> str:
        prompt = prompt_template.format(input=data)
        r = _c().messages.create(model=MODEL, max_tokens=max_tokens,
                                  messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in r.content if b.type == "text")
    return _fn


@dataclass
class Stage:
    name: str
    fn: Callable[[Any], Any]

    def run(self, data: Any) -> Any:
        print(f"[stage] {self.name} ...")
        return self.fn(data)


@dataclass
class ParallelStage:
    name: str
    stages: list[Stage]
    merge: Callable[[list[Any]], Any] = field(default=lambda xs: xs)

    def run(self, data: Any) -> Any:
        print(f"[parallel] {self.name} ({len(self.stages)} branches) ...")
        with cf.ThreadPoolExecutor(max_workers=len(self.stages)) as ex:
            results = list(ex.map(lambda s: s.run(data), self.stages))
        return self.merge(results)


class Pipeline:
    def __init__(self, stages: list[Stage | ParallelStage]):
        self.stages = stages

    def run(self, initial: Any) -> Any:
        data = initial
        for stage in self.stages:
            data = stage.run(data)
        return data


if __name__ == "__main__":
    pipe = Pipeline([
        Stage("extract", llm("List 3 key facts from:\n{input}")),
        ParallelStage("analyze", [
            Stage("sentiment", llm("Sentiment of these facts (one word):\n{input}")),
            Stage("summary", llm("One-sentence summary:\n{input}")),
        ], merge=lambda xs: {"sentiment": xs[0], "summary": xs[1]}),
        Stage("report", llm("Write a tiny report from this dict:\n{input}")),
    ])
    print(pipe.run("Our Q3 revenue grew 20% but churn rose slightly."))
