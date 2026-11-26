"""승인 판단 호스트 쪽(설계서 2-6). 모델이 아니라 호스트가 정한다. 서버 쪽 검사는 mcp_server/server.py 의 토큰 확인이다."""

from devdocs_agent import policy


def reason(name: str, annotations) -> str | None:
    """승인이 필요하면 그 이유, 아니면 None. 도구 주석과 정책 파일 두 겹 중 하나만 걸려도 승인을 받는다."""
    if annotations is not None and annotations.destructive_hint:
        return "destructiveHint"
    if name in policy.load()["require_approval"]:
        return "policy"
    return None