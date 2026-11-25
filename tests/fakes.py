"""가짜 LLM 과 가짜 검색기. client.stream_chat, Searcher.search 와 같은 모양으로 정해 둔 값을 낸다."""

import asyncio

from devdocs_agent.llm import client
from devdocs_agent.rag.search import Hit

USAGE = {"prompt_tokens": 10, "completion_tokens": 3, "reasoning_tokens": 1, "ttft_ms": 1, "ttft_content_ms": 2,
         "total_ms": 3, "tps": 1.0, "cost_usd": 0.0, "finish_reason": "stop"}


class FakeLLM:
    def __init__(self, events: list, delay: float = 0):
        self.events = events
        self.delay = delay
        self.closed = False  # 상류 스트림을 닫았는지(끊김 테스트에서 본다)

    async def __call__(self, target, messages, *, request_id, mode="rag", egress_dropped=None):
        self.messages = messages  # 검색 근거가 프롬프트에 들어갔는지 테스트에서 본다
        try:
            for ev in self.events:
                await asyncio.sleep(self.delay)
                if isinstance(ev, Exception):
                    raise ev
                yield ev
        finally:
            self.closed = True


def normal() -> list:
    return [client.Reasoning("생각"), client.Token("안"), client.Token("녕"), client.Done(USAGE)]


class FakeSearcher:
    def __init__(self, hits: list[Hit]):
        self.hits = hits

    async def search(self, query, mode, k=10):
        return self.hits[:k]


def two_hits() -> list[Hit]:
    """외부 전송 가능 청크 하나, 불가 청크 하나(가상 출처)."""
    return [Hit("open:a.md#1", "open:a.md#1", "[open a.md > 1]", 0.9, True, "공개 문서 본문", 10),
            Hit("closed:b.md#1", "closed:b.md#1", "[closed b.md > 1]", 0.8, False, "외부 전송 불가 본문", 10)]