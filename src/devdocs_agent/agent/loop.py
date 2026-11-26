"""에이전트 루프(설계서 2-6). LLM 이 도구를 고르면 MCP 로 실행해 결과를 돌려주고, 다시 LLM 을 부른다.
위험 도구 앞에서는 승인을 만들고 멈춘다. 상태는 store 에 저장해 승인 요청(다른 HTTP 요청)에서 이어 간다."""

import json
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

from devdocs_agent.agent import approvals, prompts
from devdocs_agent.llm import client
from devdocs_agent.llm.profiles import Target
from devdocs_agent.mcp_client.client import ToolBox, summary

MAX_STEPS = 6  # LLM 호출 수 상한. 넘으면 step_limit 오류로 끝낸다


@dataclass
class ToolCallEv:
    call_id: str
    name: str
    args: dict


@dataclass
class ToolResultEv:
    call_id: str
    ok: bool
    summary: str


@dataclass
class ApprovalRequired:
    approval_id: str
    name: str
    args: dict
    reason: str


@dataclass
class StepLimit:
    """LLM 호출 수 상한을 넘었다. evidence 는 EmptyAnswer 와 같다(11-26 G-1, 도구를 8번 부르고도 근거 없이 끝난 일이 있었다)."""
    steps: int
    evidence: list[dict]


@dataclass
class EmptyAnswer:
    """도구도 고르지 않고 답도 비었다. 생각 토큰이 max_tokens 를 다 써서 잘린 경우다(11-25 사전 검증에서 봄).
    evidence: 이번 실행에서 도구가 돌려준 결과. 모델이 해석하지 않은 원래 결과라 지어낸 내용이 없다(11-26 G-1)."""
    finish_reason: str | None
    evidence: list[dict]


def new_run(run_id: uuid.UUID, target: Target, question: str) -> dict:
    return {"id": run_id, "profile": target.profile, "model": target.model, "state": "running", "step": 0,
            "messages": [{"role": "system", "content": prompts.AGENT_SYSTEM}, {"role": "user", "content": question}],
            "pending": []}


async def start(store, box: ToolBox, llm: Callable, target: Target, run: dict) -> AsyncIterator:
    await store.save_run(run)
    async for ev in _steps(store, box, llm, target, run):
        yield ev


async def resume(store, box: ToolBox, llm: Callable, target: Target, run: dict, approval: dict) -> AsyncIterator:
    """승인(또는 거절)된 호출을 먼저 처리하고, 남은 호출과 루프를 이어 간다."""
    call, rest = run["pending"][0], run["pending"][1:]
    if approval["status"] == "approved":
        ok, text = await box.call(call["name"], {**call["args"], "approval_token": approval["token"]})
    else:
        ok, text = False, f"사용자가 거절함: {approval.get('note') or ''}"
    run["messages"].append({"role": "tool", "tool_call_id": call["id"], "content": text})
    run.update(state="running", pending=[])
    yield ToolResultEv(call["id"], ok, summary(text))
    async for ev in _calls(store, box, run, rest):
        yield ev
    if run["state"] == "waiting":
        return
    async for ev in _steps(store, box, llm, target, run):
        yield ev


async def _steps(store, box: ToolBox, llm: Callable, target: Target, run: dict) -> AsyncIterator:
    while run["step"] < MAX_STEPS:
        run["step"] += 1
        text, thinking, calls, finish = "", "", [], None
        async for ev in llm(target, run["messages"], request_id=uuid.uuid4(), mode="agent", tools=box.specs,
                            step=run["step"], run_id=run["id"]):
            if isinstance(ev, client.ToolCall):
                calls.append(ev)
                continue
            if isinstance(ev, client.Token):
                text += ev.delta
            elif isinstance(ev, client.Reasoning):
                thinking += ev.delta
            elif isinstance(ev, client.Done):
                finish = ev.usage.get("finish_reason")
                ev = client.Done({**ev.usage, "step": run["step"]})
            yield ev
        msg = {"role": "assistant", "content": text}
        # 도구를 여러 번 부르는 동안 앞 단계의 생각을 대화에 남긴다. 지우면 모델이 단계마다 계획을 처음부터 다시 세우다
        # 답을 쓰는 단계에서 생각만 하다 잘렸다(11-26 G-1). 칸 이름은 모델 설정(reasoning_field)을 따른다
        if thinking and (field := target.spec.get("reasoning_field")):
            msg[field] = thinking
        if calls:
            msg["tool_calls"] = [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                                 for c in calls]
        run["messages"].append(msg)
        if not calls:
            run["state"] = "done" if text.strip() else "error"
            await store.save_run(run)
            if run["state"] == "error":
                yield EmptyAnswer(finish, evidence(run["messages"]))
            return
        async for ev in _calls(store, box, run, [_parse(c) for c in calls]):
            yield ev
        if run["state"] == "waiting":
            return
        await store.save_run(run)
    run["state"] = "error"
    await store.save_run(run)
    yield StepLimit(MAX_STEPS, evidence(run["messages"]))


def evidence(messages: list[dict]) -> list[dict]:
    """대화에서 도구 호출과 그 결과를 짝지어 순서대로 꺼낸다. 결과 글자는 모델이 받은 그대로다(RESULT_CHARS 에서 잘린 것)."""
    calls = {c["id"]: c["function"] for m in messages for c in m.get("tool_calls", [])}
    out = []
    for m in messages:
        if m["role"] == "tool" and (f := calls.get(m["tool_call_id"])):
            out.append({"call_id": m["tool_call_id"], "name": f["name"], "args": f["arguments"], "result": m["content"]})
    return out


def _parse(c: client.ToolCall) -> dict:
    """인자 JSON 을 푼다. 깨졌으면 args 대신 error 를 담는다. 모델이 넣은 approval_token 은 버린다(호스트만 넣는다)."""
    try:
        args = json.loads(c.arguments or "{}")
    except json.JSONDecodeError:
        return {"id": c.id, "name": c.name, "args": {}, "error": "인자 JSON 을 읽지 못했다"}
    if not isinstance(args, dict):
        return {"id": c.id, "name": c.name, "args": {}, "error": "인자가 JSON 객체가 아니다"}
    args.pop("approval_token", None)
    return {"id": c.id, "name": c.name, "args": args}


async def _calls(store, box: ToolBox, run: dict, calls: list[dict]) -> AsyncIterator:
    """도구 호출을 차례로 실행한다. 승인이 필요한 호출을 만나면 그 호출부터 남겨 두고 멈춘다(state=waiting)."""
    for i, call in enumerate(calls):
        yield ToolCallEv(call["id"], call["name"], call["args"])
        if "error" in call:
            ok, text = False, call["error"]
        elif why := approvals.reason(call["name"], box.annotations.get(call["name"])):
            approval_id = await store.create_approval(run["id"], call["name"], call["args"])
            run.update(state="waiting", pending=calls[i:])
            await store.save_run(run)
            yield ApprovalRequired(str(approval_id), call["name"], call["args"], why)
            return
        else:
            ok, text = await box.call(call["name"], call["args"])
        run["messages"].append({"role": "tool", "tool_call_id": call["id"], "content": text})
        yield ToolResultEv(call["id"], ok, summary(text))
