"""md 청킹: 제목(##, ###) 단위, 700토큰을 넘으면 문단 단위로 나눈다(설계서 3-2)."""

import re

from devdocs_agent.ingest.text import est_tokens

MAX_TOKENS = 700
HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")
FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)


def chunk_md(text: str) -> list[tuple[str, str]]:
    """(section, 본문) 목록. section 은 '## 제목 > ### 소제목' 경로다."""
    text = FRONT_MATTER.sub("", text)
    sections: list[tuple[str, list[str]]] = [("(머리말)", [])]
    path: list[str] = []
    in_code = False
    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code  # 코드 블록 안의 # 주석을 제목으로 보지 않는다
        m = None if in_code else HEADING.match(line)
        if m:
            level = len(m.group(1))
            path = path[: max(level - 2, 0)] + [m.group(2)] if level > 1 else [m.group(2)]
            sections.append((" > ".join(path), [line]))
        else:
            sections[-1][1].append(line)
    out = []
    for section, lines in sections:
        body = "\n".join(lines).strip()
        if body:
            out.extend(split_long(section, body))
    return out


def split_long(section: str, body: str) -> list[tuple[str, str]]:
    """700토큰을 넘으면 빈 줄(문단) 경계에서 자른다. 조각 이름에 (1/3) 을 붙인다."""
    if est_tokens(body) <= MAX_TOKENS:
        return [(section, body)]
    parts, cur = [], []
    for para in re.split(r"\n\s*\n", body):
        if cur and est_tokens("\n\n".join(cur + [para])) > MAX_TOKENS:
            parts.append("\n\n".join(cur))
            cur = []
        cur.append(para)
    if cur:
        parts.append("\n\n".join(cur))
    parts = [q for p in parts for q in split_lines(p)]  # 문단 하나가 700토큰을 넘으면 줄 단위로 한 번 더
    return [(f"{section} ({i}/{len(parts)})", p) for i, p in enumerate(parts, 1)]


def split_lines(body: str) -> list[str]:
    if est_tokens(body) <= MAX_TOKENS:
        return [body]
    parts, cur = [], []
    for line in body.splitlines():
        if cur and est_tokens("\n".join(cur + [line])) > MAX_TOKENS:
            parts.append("\n".join(cur))
            cur = []
        cur.append(line)
    if cur:
        parts.append("\n".join(cur))
    return parts