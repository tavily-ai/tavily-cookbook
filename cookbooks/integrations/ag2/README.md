# AG2 + Tavily Integration

[AG2](https://github.com/ag2ai/ag2) is an open-source framework for building multi-agent AI systems.
Since **AG2 1.0.0** it ships first-party Tavily support as `TavilySearchTool`, so there is no adapter
package to install or maintain — the tool is part of AG2 itself.

## What's here

| File | Description |
|------|-------------|
| [`ag2.ipynb`](./ag2.ipynb) | Click-through notebook: set up the tool, wire it to an agent, filter results, and run a two-agent research team |

## Quick start

```bash
pip install "ag2[tavily,anthropic]>=1.0.0"
export TAVILY_API_KEY="tvly-..."
export ANTHROPIC_API_KEY="..."
```

```python
import asyncio
import os

from ag2 import Agent
from ag2.config import AnthropicConfig
from ag2.tools import TavilySearchTool

agent = Agent(
    "researcher",
    prompt="Search the web before answering, and cite the URLs you used.",
    config=AnthropicConfig(model="claude-sonnet-4-6"),
    tools=[TavilySearchTool(api_key=os.environ["TAVILY_API_KEY"])],
)


async def main() -> None:
    reply = await agent.ask("What are the newest developments in AI agent frameworks?")
    print(reply.body)


asyncio.run(main())
```

The tool is registered with the model as `tavily_search` and takes a single `query` argument. All
other Tavily parameters are bound when you construct the tool, which keeps the model's decision
surface small and the search policy under your control.

## Configuration

Every Tavily Search parameter is available on the constructor:

```python
tool = TavilySearchTool(
    api_key=os.environ["TAVILY_API_KEY"],
    max_results=10,
    search_depth="advanced",          # basic | advanced | fast | ultra-fast
    topic="news",                     # general | news | finance
    include_answer="advanced",        # False | True | "basic" | "advanced"
    include_raw_content="markdown",   # False | True | "markdown" | "text"
    include_images=True,
    time_range="week",                # day | week | month | year
    start_date="2025-01-01",
    end_date="2025-12-31",
    days=7,                           # for topic="news"
    include_domains=["arxiv.org"],
    exclude_domains=["medium.com"],
    country="us",
    auto_parameters=True,
    include_favicon=False,
)
```

Transport settings (`proxy`, `verify`, `timeout`) are forwarded to the shared HTTP client, and any
extra keyword arguments go to `AsyncTavilyClient`.

## Runtime values

Every runtime parameter accepts an AG2 `Variable`, resolved from the run context when the tool
executes rather than fixed when it is built:

```python
from ag2.annotations import Variable

tool = TavilySearchTool(
    api_key=os.environ["TAVILY_API_KEY"],
    topic=Variable("search_topic"),
    max_results=Variable("result_budget"),
)
```

## Returned shape

`tavily_search` returns a structured response rather than a raw dict:

| Field | Description |
|-------|-------------|
| `query` | The query Tavily actually ran |
| `results` | List of `{title, url, content, score}` |
| `answer` | LLM-generated answer, when `include_answer` is set |
| `images` | Image URLs, when `include_images=True` |

## Notes

- AG2's built-in Tavily tool covers the **Search** endpoint. Extract, Crawl, and Map can be added to
  an agent as ordinary AG2 `@tool` functions wrapping `AsyncTavilyClient` — the notebook shows the
  pattern.
- The tool is async and runs natively on AG2's async execution path.

## Resources

- [AG2 repository](https://github.com/ag2ai/ag2)
- [AG2 TavilySearchTool documentation](https://docs.ag2.ai/docs/user-guide/tools/common_toolkits/#tavilysearchtool)
- [Tavily developer documentation](https://docs.tavily.com/welcome)
