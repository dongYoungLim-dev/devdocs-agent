"""RAG 답변 프롬프트. 근거 청크에 [번호]를 붙여 넣고, 답변은 그 번호로 인용하게 한다."""

import re

REFUSAL = "근거 문서에서 답을 찾지 못했습니다."

SYSTEM = f"""너는 개발 문서 도우미다. 아래 [근거]를 바탕으로 한국어로 답한다.
규칙
1. 근거에 적힌 사실과, 그 사실로 계산하거나 추론할 수 있는 내용만 쓴다. 추론했다면 어느 근거에서 출발했는지 밝힌다.
2. 문장마다 근거 번호를 [1], [2]처럼 붙인다.
3. 근거가 질문과 관련이 없어 답할 수 없을 때만 다른 말 없이 "{REFUSAL}" 한 문장을 쓴다.
4. 코드 식별자, 파일 경로, 테이블 이름은 근거에 적힌 그대로 쓴다.
5. 답은 짧게 쓴다. 핵심부터 쓰고 다섯 문장을 넘기지 않는다."""


def build_messages(question: str, hits: list) -> list[dict]:
    """hits 의 순서가 근거 번호다(1부터). 번호와 청크의 짝은 retrieval 이벤트로 클라이언트에 알린다."""
    context = "\n\n".join(f"[{n}] {h.header}\n{h.text}" for n, h in enumerate(hits, 1))
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"[근거]\n{context}\n\n[질문]\n{question}"},
    ]


def cited_numbers(answer: str) -> list[int]:
    """답변에서 [n] 인용 번호를 나온 순서대로, 겹치지 않게 뽑는다. [1, 2] 처럼 쉼표로 묶은 것도 센다."""
    seen: list[int] = []
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer):
        for n in map(int, group.split(",")):
            if n not in seen:
                seen.append(n)
    return seen


def is_refusal(answer: str) -> bool:
    return REFUSAL in answer