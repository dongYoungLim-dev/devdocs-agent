"""사본 접기: 내용 해시가 같은 문서는 처음 나온 문서 하나를 대표로 삼는다(설계서 3-2)."""


def canonical_map(shas: list[str]) -> list[int]:
    """i 번째 문서의 대표 문서 번호. 대표 문서는 자기 자신을 가리킨다."""
    first: dict[str, int] = {}
    return [first.setdefault(sha, i) for i, sha in enumerate(shas)]