# ai-pipeline-builder

A modular Python pipeline system for **chaining AI tasks sequentially or in
parallel**. Each stage is a callable (typically a Claude call); the pipeline
threads each stage's output into the next, and `ParallelStage` fans work out
across threads and merges the results.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # add ANTHROPIC_API_KEY
python pipeline.py
```

## Usage

```python
from pipeline import Pipeline, Stage, ParallelStage, llm

pipe = Pipeline([
    Stage("extract", llm("Extract key facts from:\n{input}")),
    ParallelStage("analyze", [
        Stage("sentiment", llm("Sentiment of:\n{input}")),
        Stage("summary",   llm("One-line summary of:\n{input}")),
    ], merge=lambda xs: {"sentiment": xs[0], "summary": xs[1]}),
    Stage("report", llm("Write a report from:\n{input}")),
])

print(pipe.run("Our Q3 revenue grew 20% but churn rose slightly."))
```

## Concepts

- **`Stage`** — named wrapper around any `fn(data) -> data`.
- **`llm(template)`** — helper that turns a prompt template into a stage fn.
- **`ParallelStage`** — runs branches concurrently, then `merge`s outputs.
- **`Pipeline`** — runs stages in order, passing data through.

Custom (non-LLM) stages work too — any callable is a valid stage.

Model: `claude-sonnet-4-20250514`.

## License

MIT
