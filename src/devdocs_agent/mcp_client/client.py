"""호스트 쪽 MCP 클라이언트. 서버의 도구 목록을 OpenAI tools 형식으로 바꾸고, 호출 결과를 글자로 돌려준다."""

import sys

import anyio
from mcp import Client, StdioServerParameters

from devdocs_agent.llm.profiles import ROOT

CALL_TIMEOUT = 10  # 초. 넘으면 실패로 모델에 돌려준다(설계서 2-6)
RESULT_CHARS = 4000  # 도구 결과는 이 길이에서 자른다. 결과는 대부분 JSON(영문, 기호)이라 약 4자=1토큰, 설계서 2-7 건당 1,500 안쪽이다
HOST_ONLY = {"approval_token"}  # 호스트만 채우는 인자. 모델에게 보이지 않는다


def server_params(external: bool = False) -> StdioServerParameters:
    """서버를 하위 프로세스로 띄운다. 서버는 저장소의 .env 를 스스로 읽는다."""
    args = ["-m", "devdocs_agent.mcp_server.server"] + (["--external"] if external else [])
    return StdioServerParameters(command=sys.executable, args=args, cwd=ROOT)


class ToolBox:
    """연결된 MCP Client 하나를 감싼다. load() 를 한 번 부른 뒤 specs, annotations, call() 을 쓴다."""

    def __init__(self, client: Client):
        self.client = client
        self.specs: list[dict] = []  # LLM 요청의 tools 에 그대로 넣는다
        self.annotations: dict[str, object] = {}  # 도구 이름 → ToolAnnotations. 승인 판단에 쓴다

    async def load(self) -> None:
        for t in (await self.client.list_tools()).tools:
            schema = dict(t.input_schema)
            schema["properties"] = {k: v for k, v in schema.get("properties", {}).items() if k not in HOST_ONLY}
            schema["required"] = [k for k in schema.get("required", []) if k not in HOST_ONLY]
            self.specs.append({"type": "function",
                               "function": {"name": t.name, "description": t.description or "", "parameters": schema}})
            self.annotations[t.name] = t.annotations

    async def call(self, name: str, args: dict) -> tuple[bool, str]:
        """(성공 여부, 결과 글자). 실패도 예외가 아니라 글자로 돌려준다. 모델이 읽고 다음 행동을 정한다."""
        if name not in self.annotations:
            return False, f"없는 도구: {name}"
        try:
            with anyio.fail_after(CALL_TIMEOUT):
                r = await self.client.call_tool(name, args)
        except TimeoutError:
            return False, f"도구 시간 초과({CALL_TIMEOUT}초)"
        text = "\n".join(c.text for c in r.content if getattr(c, "text", None))
        if len(text) > RESULT_CHARS:
            text = text[:RESULT_CHARS] + f"\n…(잘림, 전체 {len(text)}자)"
        return not r.is_error, text


def summary(text: str, limit: int = 200) -> str:
    """SSE tool_result 이벤트에 싣는 앞부분. 본문 전체는 모델에게만 간다."""
    return text if len(text) <= limit else text[:limit] + "…"
