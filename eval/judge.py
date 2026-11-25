"""답변 채점(설계서 4-2 정답률). 답변 모델과 다른 로컬 모델이 필수 사실마다 들어 있는지 판정한다.

판정 기준: 필수 사실을 모두 담고 틀린 사실이 없으면 정답. 답 없음 문항은 채점기를 부르지 않고 거절했는지만 본다.
"""

import json
import re
import uuid

from devdocs_agent.llm import client

PROMPT = """너는 채점자다. [답변]이 [필수 사실]을 각각 담고 있는지 판정한다.
- 표현이 달라도 뜻이 같으면 담은 것으로 본다.
- [답변]에 [필수 사실]과 어긋나는 내용이 있으면 wrong 을 true 로 한다.
- 설명 없이 JSON 한 줄만 쓴다. 모양: {{"facts": [true, false, ...], "wrong": false}}
  facts 의 개수는 [필수 사실]의 개수({n}개)와 같아야 한다.

[질문]
{question}

[필수 사실]
{facts}

[답변]
{answer}"""


def parse(text: str, n: int) -> dict | None:
    """채점 모델 출력에서 JSON 을 꺼낸다. 모양이 틀리면 None(채점 실패로 따로 센다)."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        v = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    facts = v.get("facts")
    if not isinstance(facts, list) or len(facts) != n or not all(isinstance(f, bool) for f in facts):
        return None
    return {"facts": facts, "wrong": bool(v.get("wrong", False))}


async def judge(target, question: str, facts: list[str], answer: str) -> dict:
    """{"facts": [...], "wrong": bool, "correct": bool} 또는 채점 실패면 {"correct": None, "raw": 출력 앞부분}."""
    listed = "\n".join(f"{i}. {f}" for i, f in enumerate(facts, 1))
    messages = [{"role": "user", "content": PROMPT.format(n=len(facts), question=question, facts=listed, answer=answer)}]
    text = ""
    async for ev in client.stream_chat(target, messages, request_id=uuid.uuid4(), mode="judge"):
        if isinstance(ev, client.Token):
            text += ev.delta
    v = parse(text, len(facts))
    if v is None:
        return {"correct": None, "raw": text[:300]}
    return {**v, "correct": all(v["facts"]) and not v["wrong"]}