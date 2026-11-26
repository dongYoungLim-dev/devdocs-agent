"""구조 도구 find_table. 종류별 개수(by_kind)와, 길 때 잘라 알리는 note(11-26 G-1)."""

import asyncio
import json

from mcp import Client

from devdocs_agent.mcp_server import server
from devdocs_agent.structure import sql_index


class FakeConn:
    """psycopg 연결 대신. 목록 쿼리는 정해 둔 행을(kind 로 거른다), 존재 쿼리는 행이 하나라도 있는지를 돌려준다."""

    def __init__(self, rows):
        self.rows = rows
        self.params = None
        self.query = None

    def execute(self, query, params):
        self.query, self.params = query, params
        return self

    def fetchall(self):
        return self.rows if self.params["kind"] is None else [r for r in self.rows if r[3] == self.params["kind"]]

    def fetchone(self):
        assert self.query is sql_index.EXISTS_QUERY
        return (bool(self.rows),)


def rows(*kinds):
    return [("app", "ns", f"s{i}", k, "write", "a.xml", f"app:a.xml#{i}") for i, k in enumerate(kinds)]


def test_by_kind_counts_zero_kinds():
    r = sql_index.find_table(FakeConn(rows("insert", "delete", "select")), "T")
    assert r["by_kind"] == {"select": 1, "insert": 1, "update": 0, "delete": 1}


def test_by_kind_with_kind_filter_counts_only_that_kind():
    """kind 를 주면 그 종류만 센다. 다른 종류를 0 으로 적지 않는다."""
    conn = FakeConn(rows("insert", "update"))
    assert sql_index.find_table(conn, "t", kind="UPDATE")["by_kind"] == {"update": 1}
    assert conn.params["kind"] == "update"
    assert sql_index.find_table(FakeConn(rows("insert")), "t", kind="update")["by_kind"] == {"update": 0}


def test_table_exists_splits_not_found():
    """found=false 를 둘로 나눈다. 테이블이 없는 것과, 테이블은 있는데 조건에 맞는 문장이 없는 것(11-26 G-1)."""
    assert sql_index.find_table(FakeConn([]), "made_up")["table_exists"] is False
    r = sql_index.find_table(FakeConn(rows("insert", "delete")), "t", kind="update")
    assert r["found"] is False and r["table_exists"] is True


def call_find_table(monkeypatch, n, kinds=("select",), **args):
    """서버를 같은 프로세스에서 띄워 find_table 을 부른다. DB 대신 kinds 종류 문장 n 개를 돌려주게 한다."""
    real = sql_index.find_table
    fake_rows = rows(*[kinds[i % len(kinds)] for i in range(n)])
    monkeypatch.setattr(sql_index, "find_table", lambda conn, table, project=None, access=None, egress_only=False, kind=None:
                        real(FakeConn(fake_rows), table, kind=kind))

    async def scenario():
        async with Client(server.build(conn=None)) as c:
            r = await c.call_tool("find_table", {"table": "t", **args})
            return json.loads(r.content[0].text)

    return asyncio.run(scenario())


def test_server_find_table_short_has_no_note(monkeypatch):
    out = call_find_table(monkeypatch, 3)
    assert out["count"] == 3 and len(out["statements"]) == 3 and "note" not in out
    assert out["by_kind"]["update"] == 0
    assert set(out["statements"][0]) == set(server.ROW_KEYS)  # 경로와 청크 키는 빼고 보낸다


def test_server_find_table_long_is_cut_with_note(monkeypatch):
    out = call_find_table(monkeypatch, server.TABLE_ROWS + 5)
    assert out["count"] == server.TABLE_ROWS + 5 and len(out["statements"]) == server.TABLE_ROWS
    assert "note" in out and out["by_kind"]["select"] == server.TABLE_ROWS + 5  # 개수는 자르기 전 전체로 센다


def test_server_note_when_table_missing(monkeypatch):
    out = call_find_table(monkeypatch, 0)
    assert out["found"] is False and out["table_exists"] is False and "search_docs" in out["note"]


def test_server_note_when_table_has_no_such_kind(monkeypatch):
    out = call_find_table(monkeypatch, 5, kinds=("insert", "delete"), kind="update")
    assert out["found"] is False and out["table_exists"] is True and "확정" in out["note"]
    assert out["by_kind"] == {"update": 0}
