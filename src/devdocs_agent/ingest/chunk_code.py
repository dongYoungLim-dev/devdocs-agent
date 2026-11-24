"""코드 청킹(설계서 3-2): 컴포넌트, 훅, 마이그레이션, Java, JSON. 매퍼는 mapper_parser.py 가 문장 단위로 만든다."""

import re

from devdocs_agent.ingest.chunk_md import MAX_TOKENS, split_lines
from devdocs_agent.ingest.text import est_tokens

TOP_FUNCTION = re.compile(r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+(\w+)", re.MULTILINE)
TOP_EXPORT = re.compile(r"^export\s+(?:default\s+)?(?:interface|type|function|const|class)\s+(\w+)", re.MULTILINE)
CREATE_TABLE = re.compile(r"^\s*CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([\w.]+)", re.IGNORECASE | re.MULTILINE)


def chunk_code(text: str, doc_type: str) -> list[tuple[str, str]]:
    """(section, 본문) 목록. 700토큰 안이면 파일 하나가 청크 하나다."""
    if est_tokens(text) <= MAX_TOKENS:
        return [("(전체)", text)]
    boundary = {"component": TOP_EXPORT, "hook": TOP_FUNCTION, "migration": CREATE_TABLE}.get(doc_type)
    pieces = split_at(text, boundary) if boundary else [("(전체)", text)]
    out = []
    for section, body in pieces:
        parts = split_lines(body)
        out.extend([(section, parts[0])] if len(parts) == 1
                   else [(f"{section} ({i}/{len(parts)})", p) for i, p in enumerate(parts, 1)])
    return out


def split_at(text: str, pattern: re.Pattern) -> list[tuple[str, str]]:
    """선언이 시작하는 줄에서 자른다. 첫 선언 앞부분(import, 상수)은 '(상단)' 조각이 된다."""
    starts = [(m.start(), m.group(1)) for m in pattern.finditer(text)]
    if not starts:
        return [("(전체)", text)]
    pieces = [("(상단)", text[: starts[0][0]])] if text[: starts[0][0]].strip() else []
    for (pos, name), nxt in zip(starts, starts[1:] + [(len(text), "")], strict=False):
        pieces.append((name, text[pos: nxt[0]]))
    # 너무 잘게 나뉜 조각은 앞 조각에 붙여 700토큰 안에서 묶는다
    merged: list[tuple[str, str]] = []
    for section, body in pieces:
        if merged and est_tokens(merged[-1][1] + body) <= MAX_TOKENS:
            merged[-1] = (merged[-1][0], merged[-1][1] + body)
        else:
            merged.append((section, body))
    return [(s, b.strip()) for s, b in merged if b.strip()]