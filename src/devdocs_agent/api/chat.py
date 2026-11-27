"""POST /v1/chat. mode=rag 는 검색한 근거를 프롬프트에 넣어 답하고(M3), mode=agent 는 MCP 도구를 쓰는 에이전트 루프를 돈다(M4)."""

import asyncio
import os
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from openai import APIStatusError, OpenAIError
from pydantic import BaseModel

from devdocs_agent.agent import context, loop, prompts
from devdocs_agent.api import sse
from devdocs_agent.api.auth import require_key
from devdocs_agent.llm import client, profiles

router = APIRouter()
PING_SEC = 15


class ChatIn(BaseModel):
    message: str
    mode: Literal["rag", "agent"] = "rag"
    profile: str | None = None
    model: str | None = None
    sources: list[str] | None = None  # 검색할 출처 이름. 없으면 모든 출처(mode=rag 만 쓴다)


def get_stream_chat():
    """테스트에서 가짜 LLM 으로 바꿔 끼우는 자리(app.dependency_overrides)."""
    return client.stream_chat


def get_searcher(request: Request):
    """서버를 띄울 때 main.py 가 만든 검색기. 테스트에서는 가짜 검색기로 바꿔 끼운다."""
    return request.app.state.searcher


def get_store(request: Request):
    """에이전트 실행 상태와 승인 저장소(db/repo.Store). 테스트에서는 FakeStore 로 바꿔 끼운다."""
    return request.app.state.store


def get_toolbox(request: Request):
    """서버를 띄울 때 붙인 MCP 도구 상자. 테스트에서는 FakeToolBox 로 바꿔 끼운다."""
    return request.app.state.toolbox


@router.post("/v1/chat", dependencies=[Depends(require_key)])
async def chat(
        body: ChatIn,
        stream_chat: Annotated[Callable, Depends(get_stream_chat)],
        searcher: Annotated[object, Depends(get_searcher)],
        store: Annotated[object, Depends(get_store)],
        toolbox: Annotated[object, Depends(get_toolbox)],
) -> StreamingResponse:
    try:
        target = profiles.resolve(body.profile, body.model)
    except LookupError as e:
        raise HTTPException(400, str(e)) from e
    rid = uuid.uuid4()
    if body.mode == "agent":
        # 도구 결과에는 외부 전송 불가 내용이 섞일 수 있다. 외부 프로필 에이전트는 서버 --external 연결을 붙이는 M5 에서 연다
        if target.allow_egress:
            raise HTTPException(400, "agent 모드는 아직 로컬 프로필만 받는다")
        run = loop.new_run(rid, target, body.message)
        return sse_response(loop.start(store, toolbox, stream_chat, target, run), target, rid)
    messages, retrieval, dropped = [{"role": "user", "content": body.message}], None, None
    if body.mode == "rag":
        # 검색은 스트림을 열기 전에 한다(약 0.1초). 질문 임베딩이 실패하면 SSE 가 아니라 502 로 알린다
        try:
            hits, dropped = await context.retrieve(searcher, body.message, target, body.sources)
        except ValueError as e:  # 없는 출처 이름(rag.search.UnknownSource). 메시지에 쓸 수 있는 이름이 들어 있다
            raise HTTPException(400, str(e)) from e
        except OpenAIError as e:
            raise HTTPException(502, f"질문 임베딩 실패: {type(e).__name__}") from e
        messages = prompts.build_messages(body.message, hits)
        retrieval = {"hits": [{"n": n, "chunk_key": h.chunk_key, "score": round(h.score, 4)} for n, h in enumerate(hits, 1)],
                     "egress_dropped": dropped, "sources": body.sources or None}
    upstream = stream_chat(target, messages, request_id=rid, mode=body.mode, egress_dropped=dropped)
    return sse_response(upstream, target, rid, retrieval)


def sse_response(upstream: AsyncIterator, target: profiles.Target, rid: uuid.UUID,
                 retrieval: dict | None = None) -> StreamingResponse:
    return StreamingResponse(
        relay(upstream, target, rid, retrieval),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def error_data(e: Exception) -> dict:
    """SSE error 이벤트 내용. 누구 탓인지(code)를 먼저 나눈다."""
    if isinstance(e, APIStatusError):  # 상류 LLM 이 오류 응답을 보냈다(4xx, 5xx)
        return {"code": "upstream_error", "status": e.status_code, "message": str(e)[:300]}
    if isinstance(e, OpenAIError):  # 상류에 닿지 못했다(Ollama 꺼짐, 시간 초과 등)
        return {"code": "upstream_unreachable", "message": type(e).__name__}
    return {"code": "internal_error", "message": type(e).__name__}  # 우리 코드의 오류. 내부 사정은 내보내지 않는다


async def relay(
        upstream: AsyncIterator, target: profiles.Target, rid: uuid.UUID, retrieval: dict | None = None
) -> AsyncIterator[str]:
    """상류 이벤트를 SSE 로 바꾼다. 순서: meta → retrieval(rag 만) → reasoning*/token* → usage → done (실패면 … → error).
    retrieval 의 hits[].n 이 답변 속 인용 번호 [n] 과 짝이다.
    agent 는 LLM 호출마다 reasoning*/token* → usage(step) 가 오고, 그 사이에 tool_call → tool_result 가 낀다.
    approval_required 를 보내면 스트림을 끝낸다(done 없음). 승인 API 가 새 스트림으로 이어 간다.
    답이 비거나(empty_answer) 호출 수 상한을 넘으면(step_limit) 그때까지 모은 도구 결과를 evidence 로 보낸 뒤 error 로 끝낸다.

    상류는 별도 태스크가 읽어 큐에 넣는다. 그래야 생각이 길어 15초 동안 아무것도 안 와도 ping 을 보낼 수 있다.
    클라이언트가 끊으면 Starlette 가 이 생성기를 취소하고, finally 에서 상류 태스크를 취소한다.
    그러면 client.stream_chat 의 finally 가 상류 HTTP 스트림을 닫아 모델이 생성을 멈춘다.
    """
    show_reasoning = os.getenv("SHOW_REASONING", "false").lower() == "true"
    queue: asyncio.Queue = asyncio.Queue()

    async def pump() -> None:
        try:
            async for ev in upstream:
                queue.put_nowait(ev)
        except Exception as e:  # noqa: BLE001 - 어떤 오류든 큐로 넘겨 SSE error 이벤트로 바꾼다
            queue.put_nowait(e)
        finally:
            queue.put_nowait(None)  # 끝 표시

    task = asyncio.create_task(pump())
    base = {"request_id": str(rid)}
    try:
        yield sse.event("meta", {**base, "profile": target.profile, "model": target.model})
        if retrieval is not None:
            yield sse.event("retrieval", {**base, **retrieval})
        while True:
            try:
                ev = await asyncio.wait_for(queue.get(), PING_SEC)
            except TimeoutError:
                yield sse.PING
                continue
            if ev is None:
                break
            if isinstance(ev, Exception):
                yield sse.event("error", {**base, **error_data(ev)})
                return
            if isinstance(ev, client.Reasoning):
                if show_reasoning:  # 끄면 보내지 않고 개수만 usage.reasoning_tokens 로 센다
                    yield sse.event("reasoning", {**base, "delta": ev.delta})
            elif isinstance(ev, client.Token):
                yield sse.event("token", {**base, "delta": ev.delta})
            elif isinstance(ev, client.Done):
                yield sse.event("usage", {**base, **ev.usage})
            elif isinstance(ev, loop.ToolCallEv):
                yield sse.event("tool_call", {**base, "call_id": ev.call_id, "name": ev.name, "args": ev.args})
            elif isinstance(ev, loop.ToolResultEv):
                yield sse.event("tool_result", {**base, "call_id": ev.call_id, "ok": ev.ok, "summary": ev.summary})
            elif isinstance(ev, loop.ApprovalRequired):
                yield sse.event("approval_required", {**base, "approval_id": ev.approval_id, "name": ev.name,
                                                      "args": ev.args, "reason": ev.reason})
                return
            elif isinstance(ev, loop.StepLimit | loop.EmptyAnswer):
                # 답은 못 만들었어도 도구가 찾은 결과는 사실이다. 모델 해석 없이 그대로 보내고 오류로 끝낸다(11-26 G-1)
                if ev.evidence:
                    yield sse.event("evidence", {**base, "note": "모델이 답을 만들지 못했다. 아래는 도구 결과 원문이고 모델이 해석하지 않았다",
                                                 "items": ev.evidence})
                if isinstance(ev, loop.StepLimit):
                    err = {"code": "step_limit", "message": f"LLM 호출 {ev.steps}번 안에 끝나지 않았다"}
                else:
                    err = {"code": "empty_answer", "finish_reason": ev.finish_reason}
                yield sse.event("error", {**base, **err, "evidence": len(ev.evidence)})
                return
        yield sse.event("done", base)
    finally:
        task.cancel()