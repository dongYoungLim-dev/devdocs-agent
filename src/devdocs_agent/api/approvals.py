"""승인 API(설계서 2-5, 2-6). 승인하면 멈춘 에이전트 실행을 이어 가고, 그 진행을 SSE 로 돌려준다."""

import uuid
from collections.abc import Callable
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from devdocs_agent.agent import loop
from devdocs_agent.api.auth import require_key
from devdocs_agent.api.chat import get_store, get_stream_chat, get_toolbox, sse_response
from devdocs_agent.llm import profiles

router = APIRouter(dependencies=[Depends(require_key)])


class DecisionIn(BaseModel):
    decision: Literal["approve", "reject"]
    note: str | None = None


@router.get("/v1/approvals")
async def list_pending(store: Annotated[object, Depends(get_store)]) -> list[dict]:
    return await store.pending()


@router.post("/v1/approvals/{approval_id}")
async def decide(
        approval_id: uuid.UUID,
        body: DecisionIn,
        store: Annotated[object, Depends(get_store)],
        toolbox: Annotated[object, Depends(get_toolbox)],
        stream_chat: Annotated[Callable, Depends(get_stream_chat)],
) -> StreamingResponse:
    approval = await store.decide(approval_id, body.decision, body.note)
    if approval is None:
        # 없는 승인이면 404, 이미 결정된 승인이면 409(같은 승인에 두 번 온 요청)
        raise HTTPException(409 if await store.exists(approval_id) else 404, "이미 결정된 승인이다")
    run = await store.load_run(approval["run_id"])
    target = profiles.resolve(run["profile"], run["model"])
    return sse_response(loop.resume(store, toolbox, stream_chat, target, run, approval), target, run["id"])