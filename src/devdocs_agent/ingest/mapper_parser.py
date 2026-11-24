"""MyBatis 매퍼 파서: 문장을 꺼내 <include> 를 펼치고, 동적 태그를 걷어 내고, 테이블을 뽑는다(설계서 3-2, 8장)."""

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

STATEMENT_TAGS = ("select", "insert", "update", "delete")
DYNAMIC_PREFIX = {"where": " WHERE ", "set": " SET "}


@dataclass
class Statement:
    namespace: str
    statement_id: str
    kind: str  # select | insert | update | delete
    sql: str  # include 를 펼치고 동적 태그를 걷어 낸 SQL
    tables: dict[str, str] = field(default_factory=dict)  # 테이블 이름 → read | write


def parse_namespace(xml_text: str) -> tuple[str, ET.Element]:
    root = ET.fromstring(xml_text)  # DOCTYPE 의 외부 DTD 는 내려받지 않는다(expat 기본 동작)
    return root.get("namespace", ""), root


def fragments_of(namespace: str, root: ET.Element) -> dict[str, ET.Element]:
    """<sql id> 조각을 'namespace.id' 전체 이름으로 등록한다. 짧은 id 는 파일마다 겹친다(cols 가 15곳)."""
    return {f"{namespace}.{el.get('id')}": el for el in root.iter("sql")}


def statements_of(namespace: str, root: ET.Element, fragments: dict[str, ET.Element]) -> list[Statement]:
    out = []
    for el in root:
        if el.tag in STATEMENT_TAGS:
            sql = " ".join(render(el, namespace, fragments, depth=0).split())
            out.append(Statement(namespace, el.get("id"), el.tag, sql, extract_tables(sql, el.tag)))
    return out


def render(el: ET.Element, namespace: str, fragments: dict[str, ET.Element], depth: int) -> str:
    """요소를 SQL 글자로 편다. <if>, <foreach>, <choose> 는 태그만 걷고 안의 글자는 남긴다."""
    if depth > 10:
        return ""  # include 가 서로를 부르는 순환을 막는다
    parts = [el.text or ""]
    for child in el:
        if child.tag == "include":
            ref = child.get("refid", "")
            # MyBatis 규칙: 점이 있으면 다른 파일의 전체 이름, 없으면 같은 namespace 의 조각
            # 주의: 자식 요소가 없는 Element 는 bool() 이 False 라서 `a or b` 로 고르면 안 된다
            frag = fragments.get(ref if "." in ref else f"{namespace}.{ref}")
            parts.append(render(frag, namespace, fragments, depth + 1) if frag is not None else f" /*missing:{ref}*/ ")
        elif child.tag == "bind":
            pass  # 변수 선언이라 SQL 에 들어가지 않는다
        elif child.tag == "trim":
            parts.append(" " + (child.get("prefix") or "") + " " + render(child, namespace, fragments, depth + 1))
        else:
            parts.append(DYNAMIC_PREFIX.get(child.tag, " ") + render(child, namespace, fragments, depth + 1))
        parts.append(child.tail or "")
    return "".join(parts)


COMMENT = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)
STRING = re.compile(r"'(?:''|[^'])*'")
PARAM = re.compile(r"[#$]\{[^}]*\}")
CTE = re.compile(r"\b(\w+)\s+AS\s+(?:NOT\s+)?(?:MATERIALIZED\s+)?\(", re.IGNORECASE)
# MySQL: INSERT IGNORE INTO, REPLACE INTO. "ON DUPLICATE KEY UPDATE col" 과 "DO UPDATE SET" 의 UPDATE 는 테이블이 아니다
WRITE_TARGET = re.compile(r"\b(?:(?:INSERT|REPLACE)\s+(?:IGNORE\s+)?INTO|(?<!KEY )(?<!DO )UPDATE|DELETE\s+FROM|MERGE\s+INTO)"
                          r"\s+([A-Za-z_][\w.]*)", re.IGNORECASE)
JOIN_TARGET = re.compile(r"\b(?:JOIN|USING)\s+([A-Za-z_][\w.]*)(?!\s*\()", re.IGNORECASE)
FROM_LIST = re.compile(r"\bFROM\s+(.+?)(?=\b(?:WHERE|GROUP|ORDER|LIMIT|OFFSET|HAVING|UNION|EXCEPT|INTERSECT|"
                       r"JOIN|LEFT|RIGHT|INNER|FULL|CROSS|ON|RETURNING|FOR|WINDOW)\b|\)|;|$)", re.IGNORECASE)
NOT_TABLE = {"select", "lateral", "unnest", "generate_series", "dual", "values", "only", "set"}


def extract_tables(sql: str, kind: str) -> dict[str, str]:
    s = PARAM.sub("?", STRING.sub("''", COMMENT.sub(" ", sql)))
    ctes = {m.group(1).lower() for m in CTE.finditer(s)} if re.match(r"\s*WITH\b", s, re.IGNORECASE) else set()
    found: dict[str, str] = {}

    def add(name: str, access: str) -> None:
        name = name.lower().split(".")[-1]  # 스키마 이름은 떼고 테이블 이름만 남긴다
        if name in NOT_TABLE or name in ctes:
            return
        if found.get(name) != "write":  # 같은 문장에서 쓰기와 읽기가 겹치면 쓰기로 본다
            found[name] = access

    if kind != "select":  # SELECT 의 FOR UPDATE 는 쓰기 대상이 아니다
        for m in WRITE_TARGET.finditer(s):
            add(m.group(1), "write")
    for m in JOIN_TARGET.finditer(s):
        add(m.group(1), "read")
    for m in FROM_LIST.finditer(s):
        for item in m.group(1).split(","):
            item = item.strip()
            if item and not item.startswith("(") and re.match(r"[A-Za-z_][\w.]*", item):
                name = re.match(r"[A-Za-z_][\w.]*", item).group(0)
                if not re.match(rf"{re.escape(name)}\s*\(", item):  # 함수 호출은 테이블이 아니다
                    add(name, "read")
    return found