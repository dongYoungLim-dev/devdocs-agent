"""LLM 호출은 이 파일 한 곳에서만 한다. 호출마다 requests 테이블에 1행을 남긴다."""

import asyncio
import time
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator
from dataclasses import dataclass

import anyio
from openai import AsyncOpenAI, OpenAIError

from devdocs_agent.db import repo
from devdocs_agent.llm.metrics import Meter
from devdocs_agent.llm.profiles import EmbedTarget, Target


@dataclass
class Reasoning:
    delta: str


@dataclass
class Token:
    delta: str


@dataclass
class ToolCall:
    """모델이 고른 도구 호출 1건(M4). arguments 는 JSON 문자열 그대로다. 파싱은 에이전트 루프가 한다."""
    id: str
    name: str
    arguments: str


@dataclass
class Done:
    usage: dict  # Meter.summary(). SSE usage 이벤트에 그대로 쓴다


_clients: dict[tuple[str, str], AsyncOpenAI] = {}
_last_call: dict[str, float] = {}
_pace_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)


def _client(t: Target) -> AsyncOpenAI:
    key = (t.base_url, t.api_key)
    if key not in _clients:
        # SDK 자동 재시도는 끈다. 재시도가 섞이면 TTFT 가 부풀고, 실패도 결과로 남겨야 한다
        _clients[key] = AsyncOpenAI(base_url=t.base_url, api_key=t.api_key, timeout=300, max_retries=0)
    return _clients[key]


async def _pace(t: Target) -> None:
    """models.yaml 에 rpm 이 있는 모델만 요청 사이를 60/rpm 초 띄운다(M0 smoke 의 Pacer 와 같은 규칙)."""
    rpm = t.spec.get("rpm")
    if not rpm:
        return
    async with _pace_locks[t.model]:
        delay = _last_call.get(t.model, 0) + 60 / rpm - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        _last_call[t.model] = time.monotonic()


async def stream_chat(
        t: Target, messages: list[dict], *, request_id: uuid.UUID, mode: str = "rag", egress_dropped: int | None = None,
        tools: list[dict] | None = None, step: int = 1, run_id: uuid.UUID | None = None,
) -> AsyncIterator[Reasoning | Token | ToolCall | Done]:
    """스트리밍 호출 1회. 생각 토큰과 답변 토큰을 나눠 내보내고, 도구 호출이 있으면 ToolCall 을, 마지막에 Done(usage) 을 낸다.
   egress_dropped: RAG 근거에서 외부 전송 규칙으로 뺀 청크 수. requests 행에만 남긴다(M3).
   tools, step, run_id: 에이전트 루프용(M4). 실행 하나의 몇 번째 호출인지 requests 행에 남긴다."""
    body = {"model": t.model, "messages": messages, "stream": True, "stream_options": {"include_usage": True}}
    if tools:
        body["tools"] = tools
    for k in ("temperature", "max_tokens"):  # null 이면 요청에 넣지 않는다
        if t.spec.get(k) is not None:
            body[k] = t.spec[k]
    field = t.spec.get("reasoning_field")
    await _pace(t)  # 요청 간격 대기는 시계를 켜기 전에 한다. 기다린 시간이 TTFT 에 섞이지 않게
    meter = Meter(request_id, t.profile, t.model, t.spec, mode)
    meter.row.update(egress_dropped=egress_dropped, step=step, run_id=run_id)
    calls: dict[int, dict] = {}  # 도구 호출은 조각으로 온다. index 별로 이어 붙인다(설계서 12-4)
    stream = None
    try:
        stream = await _client(t).chat.completions.create(**body)
        async for chunk in stream:
            if chunk.usage:
                meter.usage = chunk.usage.model_dump(exclude_none=True)
            if not chunk.choices:
                continue  # include_usage 의 마지막 청크는 choices 가 비어 있다
            choice = chunk.choices[0]
            if choice.finish_reason:
                meter.finish_reason = choice.finish_reason
            # 생각 토큰 필드는 SDK 정의에 없어서 속성으로 붙어 온다(extra="allow"). Gemini 는 field 가 null
            if field and (text := getattr(choice.delta, field, None)):
                meter.mark_reasoning()
                yield Reasoning(text)
            if choice.delta.content:
                meter.mark_content()
                yield Token(choice.delta.content)
            for tc in choice.delta.tool_calls or []:
                meter.mark_content()  # 도구 호출도 답의 일부로 본다. 첫 답 토큰 시각(ttft_content_ms)이 비지 않게
                part = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                part["id"] = tc.id or part["id"]
                if tc.function:
                    part["name"] += tc.function.name or ""
                    part["arguments"] += tc.function.arguments or ""
        for i in sorted(calls):
            c = calls[i]
            yield ToolCall(c["id"] or f"call_{i}", c["name"], c["arguments"])
        meter.status = "ok"
        yield Done(meter.summary())
    except OpenAIError as e:
        meter.fail(e)
        raise
    finally:
        # 취소(클라이언트 끊김)로 들어와도 상류 스트림을 닫고 행을 남긴다. shield 가 없으면 이 await 들도 취소된다
        with anyio.CancelScope(shield=True):
            if stream is not None:
                await stream.close()
            await repo.insert_request(meter.to_row())

async def embed(t: EmbedTarget, texts: list[str], *, mode: str = "embed") -> list[list[float]]:
    """임베딩 1회(여러 문장 묶음). 저장소 규칙대로 이 호출도 requests 에 1행을 남긴다(mode='embed')."""
    client = _clients.setdefault((t.base_url, "ollama"), AsyncOpenAI(base_url=t.base_url, api_key="ollama", timeout=300, max_retries=0))

    t0 = time.perf_counter()
    row = {"id": uuid.uuid4(), "profile": t.profile, "model": t.model, "mode": mode, "step": 1, "status": "error"}
    try:
        res = await client.embeddings.create(model=t.model, input=texts)
        row.update(status="ok", prompt_tokens=res.usage.prompt_tokens if res.usage else None)
        return [d.embedding for d in res.data]
    except OpenAIError as e:
        row["error"] = f"{type(e).__name__}: {e}"[:4000]
        raise
    finally:
        row["total_ms"] = round((time.perf_counter() - t0) * 1000)
        with anyio.CancelScope(shield=True):
            await repo.insert_request(row)