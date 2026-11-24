"""구조 계층: 컴포넌트 props 와 디자인 토큰을 확정해서 돌려준다(설계서 2-9 component_api, token_lookup)."""

import psycopg


def component_api(conn: psycopg.Connection, name: str) -> dict:
    row = conn.execute("select name, file_path, summary, props from components where lower(name) = lower(%s)",
                       (name,)).fetchone()
    if not row:
        return {"name": name, "found": False}
    return {"name": row[0], "found": True, "file_path": row[1], "summary": row[2], "props": row[3]}


def token_lookup(conn: psycopg.Connection, name_or_value: str) -> dict:
    """이름 일부나 값으로 찾는다. 테마마다 값이 다르므로 테마별 행을 모두 돌려준다."""
    rows = conn.execute("select name, theme, value, type, doc from tokens where name ilike %s or value = %s "
                        "order by name, theme limit 50", (f"%{name_or_value}%", name_or_value)).fetchall()
    cols = ("name", "theme", "value", "type", "doc")
    return {"query": name_or_value, "found": bool(rows), "tokens": [dict(zip(cols, r, strict=True)) for r in rows]}