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


AGENT_SYSTEM = f"""너는 개발 문서 도우미다. 도구로 근거를 찾아 한국어로 답한다.
규칙
1. 사실은 도구 결과에서만 가져온다. 도구 결과로 답할 수 없으면 "{REFUSAL}" 한 문장을 쓴다.
2. 테이블, 컴포넌트, 토큰 이름을 알면 구조 도구(find_table, get_statement, component_api, token_lookup)를 먼저 쓴다.
   found=false 면 없다고 답하고 비슷한 것을 대신 내놓지 않는다. 구조 도구 결과는 빠짐없는 목록이다(note 가 없으면).
   find_table 의 by_kind 에서 찾는 종류(예: update)가 0 이면 그 종류는 없다고 답한다.
   found=false 면 무엇이 없는지 note 대로 쓴다. 테이블이 없는 것과 그 테이블에 찾는 문장이 없는 것은 다르다.
   질문에 없는 테이블 이름을 지어 넣지 않는다. 질문이 한국어 낱말(예: 사용자 계정)로 테이블을 가리키면 search_docs 로 실제 이름을 먼저 찾는다.
3. 이름을 모르거나 이유, 규칙을 묻는 질문이면 search_docs 로 찾는다.
4. 답 끝에 근거로 쓴 청크 키나 파일 경로를 적는다.
5. 외부에 남는 작업(create_github_issue)은 사용자가 요청했을 때만 부른다.
6. 확신이 없으면 오래 고민하지 말고 나눠 답한다: 도구로 확인한 것, 찾지 못한 것, 뜻이 둘로 읽히는 낱말.
   같은 도구를 같은 인자로 다시 부르지 않는다."""
