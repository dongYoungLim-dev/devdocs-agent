"""가짜 LLM, 검색기, 도구 상자, 저장소. 진짜와 같은 모양으로 정해 둔 값을 낸다(DB, Ollama, MCP 서버 없이 돈다)."""

import asyncio
import copy
import uuid

import mcp_types as types

from devdocs_agent.llm import client
from devdocs_agent.rag.search import Hit, UnknownSource

USAGE = {"prompt_tokens": 10, "completion_tokens": 3, "reasoning_tokens": 1, "ttft_ms": 1, "ttft_content_ms": 2,
         "total_ms": 3, "tps": 1.0, "cost_usd": 0.0, "finish_reason": "stop"}


class FakeLLM:
    def __init__(self, events: list, delay: float = 0):
        self.events = events
        self.delay = delay
        self.closed = False  # 상류 스트림을 닫았는지(끊김 테스트에서 본다)

    async def __call__(self, target, messages, *, request_id, mode="rag", egress_dropped=None, **_agent_args):
        self.messages = list(messages)  # 검색 근거가 프롬프트에 들어갔는지 테스트에서 본다. 호출 뒤 루프가 덧붙인 것은 빼고 본다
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
    """known 에 없는 출처 이름을 받으면 진짜 검색기처럼 UnknownSource 를 던진다. 받은 sources 는 seen 에 남긴다."""

    def __init__(self, hits: list[Hit], known: tuple[str, ...] = ("open", "closed")):
        self.hits, self.known, self.seen = hits, known, []

    async def search(self, query, mode, k=10, sources=None):
        self.seen.append(sources)
        if unknown := set(sources or []) - set(self.known):
            raise UnknownSource(f"없는 출처: {', '.join(sorted(unknown))}")
        return self.hits[:k]


def two_hits() -> list[Hit]:
    """외부 전송 가능 청크 하나, 불가 청크 하나(가상 출처)."""
    return [Hit("open:a.md#1", "open:a.md#1", "[open a.md > 1]", 0.9, True, "공개 문서 본문", 10),
            Hit("closed:b.md#1", "closed:b.md#1", "[closed b.md > 1]", 0.8, False, "외부 전송 불가 본문", 10)]


class ScriptedLLM:
    """에이전트용 가짜 LLM. 호출마다 scripts 의 다음 목록을 내고, 목록이 떨어지면 마지막 것을 되풀이한다.
    받은 messages(사본)와 step 을 calls 에 남긴다."""

    def __init__(self, *scripts: list):
        self.scripts = scripts
        self.calls: list[dict] = []

    async def __call__(self, target, messages, *, request_id, mode="rag", tools=None, step=1, run_id=None, **_):
        self.calls.append({"messages": copy.deepcopy(messages), "step": step, "tools": tools})
        for ev in self.scripts[min(len(self.calls), len(self.scripts)) - 1]:
            yield ev


def tool_call(name: str, args: str, call_id: str = "c1") -> list:
    """도구 하나를 고르고 끝나는 LLM 호출 한 번."""
    return [client.ToolCall(call_id, name, args), client.Done({**USAGE, "finish_reason": "tool_calls"})]


class FakeToolBox:
    """find_table(읽기)와 create_github_issue(위험) 두 도구. 받은 호출을 calls 에 남긴다."""

    def __init__(self):
        self.specs = [{"type": "function", "function": {"name": n, "parameters": {}}} for n in ("find_table", "create_github_issue")]
        self.annotations = {"find_table": types.ToolAnnotations(readOnlyHint=True),
                            "create_github_issue": types.ToolAnnotations(destructiveHint=True)}
        self.calls: list[tuple[str, dict]] = []

    async def call(self, name, args):
        self.calls.append((name, args))
        return True, f"{name} 결과"


class FakeStore:
    """db/repo.Store 의 메모리판. decide 는 pending 일 때만 바꾸는 규칙까지 같게 한다."""

    def __init__(self):
        self.runs: dict = {}
        self.approvals: dict = {}

    async def save_run(self, run):
        self.runs[run["id"]] = copy.deepcopy(run)

    async def load_run(self, run_id):
        return copy.deepcopy(self.runs.get(run_id))

    async def create_approval(self, run_id, tool, args):
        approval_id = uuid.uuid4()
        self.approvals[approval_id] = {"run_id": run_id, "tool": tool, "args": args, "status": "pending"}
        return approval_id

    async def decide(self, approval_id, decision, note):
        a = self.approvals.get(approval_id)
        if a is None or a["status"] != "pending":
            return None
        a.update(status="approved" if decision == "approve" else "rejected", note=note,
                 token="t-" + approval_id.hex if decision == "approve" else None)
        return dict(a)

    async def exists(self, approval_id):
        return approval_id in self.approvals

    async def pending(self):
        return [{"id": str(k), **v} for k, v in self.approvals.items() if v["status"] == "pending"]