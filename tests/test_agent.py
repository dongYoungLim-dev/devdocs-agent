"""에이전트 루프, 승인, 재개(설계서 2-6). 가짜 LLM, 도구 상자, 저장소로 돈다."""

import asyncio

import mcp_types as types
import pytest
from fastapi.testclient import TestClient
from mcp import Client

from devdocs_agent.agent import approvals, loop
from devdocs_agent.api import chat
from devdocs_agent.api.main import app
from devdocs_agent.llm import client
from devdocs_agent.mcp_client.client import ToolBox
from devdocs_agent.mcp_server import server
from tests.fakes import (
    USAGE,
    FakeSearcher,
    FakeStore,
    FakeToolBox,
    ScriptedLLM,
    normal,
    tool_call,
)
from tests.test_chat_sse import KEY, parse

ISSUE = '{"repo": "dongYoungLim-dev/devdocs-agent", "title": "규칙 충돌", "body": "본문"}'


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("API_KEY", KEY)
    monkeypatch.setenv("PROFILE", "onprem")
    store, box = FakeStore(), FakeToolBox()
    app.dependency_overrides[chat.get_searcher] = lambda: FakeSearcher([])
    app.dependency_overrides[chat.get_store] = lambda: store
    app.dependency_overrides[chat.get_toolbox] = lambda: box
    yield TestClient(app), store, box
    app.dependency_overrides.clear()


def run(api: TestClient, llm: ScriptedLLM, url="/v1/chat", **body) -> list[tuple[str, dict]]:
    app.dependency_overrides[chat.get_stream_chat] = lambda: llm
    r = api.post(url, json=body or {"message": "질문", "mode": "agent"}, headers={"X-API-Key": KEY})
    assert r.status_code == 200, r.text
    return parse(r.text)


def names(events):
    return [e for e, _ in events]


def test_tool_result_goes_back_to_model(env):
    api, _, box = env
    llm = ScriptedLLM(tool_call("find_table", '{"table": "users"}'), normal())
    events = run(api, llm)
    assert names(events) == ["meta", "usage", "tool_call", "tool_result", "token", "token", "usage", "done"]
    assert [d["step"] for e, d in events if e == "usage"] == [1, 2]
    assert box.calls == [("find_table", {"table": "users"})]
    assert llm.calls[1]["messages"][-1] == {"role": "tool", "tool_call_id": "c1", "content": "find_table 결과"}


def test_destructive_tool_waits_for_approval(env):
    api, store, box = env
    events = run(api, ScriptedLLM(tool_call("create_github_issue", ISSUE)))
    assert names(events) == ["meta", "usage", "tool_call", "approval_required"]
    assert events[-1][1]["reason"] == "destructiveHint"
    assert box.calls == []  # 승인 전에는 실행하지 않는다
    assert next(iter(store.runs.values()))["state"] == "waiting"


def test_approve_resumes_with_token_once(env):
    api, _, box = env
    approval_id = run(api, ScriptedLLM(tool_call("create_github_issue", ISSUE)))[-1][1]["approval_id"]
    url = f"/v1/approvals/{approval_id}"
    events = run(api, ScriptedLLM(normal()), url=url, decision="approve")
    assert names(events) == ["meta", "tool_result", "token", "token", "usage", "done"]
    name, args = box.calls[0]
    assert name == "create_github_issue" and args["approval_token"].startswith("t-")
    again = api.post(url, json={"decision": "approve"}, headers={"X-API-Key": KEY})
    assert again.status_code == 409


def test_reject_tells_model(env):
    api, _, box = env
    approval_id = run(api, ScriptedLLM(tool_call("create_github_issue", ISSUE)))[-1][1]["approval_id"]
    llm = ScriptedLLM(normal())
    run(api, llm, url=f"/v1/approvals/{approval_id}", decision="reject", note="중복 이슈")
    assert box.calls == []
    assert llm.calls[0]["messages"][-1]["content"] == "사용자가 거절함: 중복 이슈"


def test_model_cannot_supply_token(env):
    """모델이 approval_token 을 지어 넣어도 버리고 승인을 받는다."""
    api, _, box = env
    forged = ISSUE[:-1] + ', "approval_token": "guess"}'
    events = run(api, ScriptedLLM(tool_call("create_github_issue", forged)))
    assert names(events)[-1] == "approval_required"
    assert "approval_token" not in events[-1][1]["args"] and box.calls == []


def test_step_limit(env):
    """호출 수 상한을 넘으면 그때까지의 도구 결과를 evidence 로 보내고 step_limit 으로 끝낸다(11-26 G-1)."""
    api, _, _ = env
    events = run(api, ScriptedLLM(tool_call("find_table", '{"table": "users"}')))
    assert events[-1][0] == "error" and events[-1][1]["code"] == "step_limit"
    assert names(events).count("usage") == loop.MAX_STEPS
    assert events[-2][0] == "evidence" and len(events[-2][1]["items"]) == loop.MAX_STEPS
    assert events[-1][1]["evidence"] == loop.MAX_STEPS


def test_empty_answer_is_error(env):
    """생각만 하다 max_tokens 에 잘려 답이 비면 done 이 아니라 error 로 끝낸다."""
    api, store, _ = env
    events = run(api, ScriptedLLM([client.Reasoning("생각"), client.Done({**USAGE, "finish_reason": "length"})]))
    assert names(events) == ["meta", "usage", "error"]
    assert events[-1][1] == {**events[-1][1], "code": "empty_answer", "finish_reason": "length"}
    assert next(iter(store.runs.values()))["state"] == "error"


def test_empty_answer_sends_evidence(env):
    """도구를 부른 뒤 답을 쓰다 잘리면, 모은 도구 결과를 evidence 로 보내고 error 로 끝낸다(11-26 G-1)."""
    api, store, _ = env
    llm = ScriptedLLM(tool_call("find_table", '{"table": "users"}'),
                      [client.Reasoning("생각"), client.Done({**USAGE, "finish_reason": "length"})])
    events = run(api, llm)
    assert names(events) == ["meta", "usage", "tool_call", "tool_result", "usage", "evidence", "error"]
    assert events[-2][1]["items"] == [{"call_id": "c1", "name": "find_table", "args": '{"table": "users"}',
                                       "result": "find_table 결과"}]
    assert events[-1][1]["code"] == "empty_answer" and events[-1][1]["evidence"] == 1
    assert next(iter(store.runs.values()))["state"] == "error"


def test_reasoning_kept_between_steps(env):
    """앞 단계의 생각을 다음 LLM 호출의 대화에 남긴다. 칸 이름은 models.yaml 의 reasoning_field 다(11-26 G-1)."""
    api, _, _ = env
    first = [client.Reasoning("표를 찾자"), *tool_call("find_table", '{"table": "users"}')]
    llm = ScriptedLLM(first, normal())
    run(api, llm)
    assistant = llm.calls[1]["messages"][-2]
    assert assistant["role"] == "assistant" and assistant["reasoning"] == "표를 찾자"


def test_external_profile_agent_is_400(env, monkeypatch):
    api, _, _ = env
    monkeypatch.setenv("GEMINI_API_KEY", "test-only")
    r = api.post("/v1/chat", json={"message": "질문", "mode": "agent", "profile": "gemini"}, headers={"X-API-Key": KEY})
    assert r.status_code == 400


def test_policy_layer_without_annotation():
    """도구 주석이 빠져도 정책 파일이 승인을 요구한다(호스트 쪽 두 겹)."""
    assert approvals.reason("create_github_issue", types.ToolAnnotations()) == "policy"
    assert approvals.reason("find_table", types.ToolAnnotations(readOnlyHint=True)) is None


def test_server_rejects_without_valid_token(monkeypatch):
    """호스트가 승인을 건너뛰어도 MCP 서버가 막는다(서버 쪽 겹). 토큰 칸은 모델에게 보이지 않는다."""
    monkeypatch.setattr(server, "consume_token", lambda *a: None)  # DB 대신: 맞는 토큰이 없다

    async def scenario():
        async with Client(server.build(conn=None)) as c:  # 서버를 같은 프로세스에서 띄운다
            box = ToolBox(c)
            await box.load()
            spec = next(s for s in box.specs if s["function"]["name"] == "create_github_issue")
            args = {"repo": "dongYoungLim-dev/devdocs-agent", "title": "t", "body": "b"}
            return (spec["function"]["parameters"]["properties"], await box.call("create_github_issue", args),
                    await box.call("create_github_issue", {**args, "approval_token": "guess"}))

    props, no_token, guessed = asyncio.run(scenario())
    assert "approval_token" not in props
    assert no_token[0] is False and "승인 토큰이 없다" in no_token[1]
    assert guessed[0] is False and "맞지 않거나" in guessed[1]


def test_search_docs_rejects_unknown_source_before_embedding(monkeypatch):
    """search_docs 는 없는 출처 이름을 받으면 임베딩을 부르지 않고 쓸 수 있는 이름을 note 로 알린다. sources 칸은 모델에게 보인다."""
    async def no_embed(*a, **k):
        raise AssertionError("임베딩을 불렀다")
    monkeypatch.setattr(server.client, "embed", no_embed)

    async def scenario():
        async with Client(server.build(conn=None)) as c:
            box = ToolBox(c)
            await box.load()
            spec = next(s for s in box.specs if s["function"]["name"] == "search_docs")
            return spec["function"], await box.call("search_docs", {"query": "q", "sources": ["nope"]})

    spec, (ok, text) = asyncio.run(scenario())
    assert "sources" in spec["parameters"]["properties"] and "출처 이름" in spec["description"]
    assert ok is True and "없는 출처 이름: nope" in text and '"hits": []' in text
