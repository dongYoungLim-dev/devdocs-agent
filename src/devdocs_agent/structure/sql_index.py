"""구조 계층: 테이블을 쓰는 SQL 문장을 확정해서 돌려준다. 순위가 없고, 없으면 found=false 다(설계서 2-9)."""

import psycopg

KINDS = ("select", "insert", "update", "delete")  # sql_statements.kind 에 들어가는 네 종류(적재 때 정한다)

QUERY = """
        select s.project, s.namespace, s.statement_id, s.kind, r.access, d.path, s.chunk_key
        from sql_table_refs r
                 join sql_statements s on s.id = r.statement_id
                 join documents d on d.id = s.doc_id
        where r.table_name = %(table)s
          and (%(project)s::text is null or s.project = %(project)s)
          and (%(access)s::text is null or r.access = %(access)s)
          and (not %(egress_only)s or d.egress)
          and (%(kind)s::text is null or s.kind = %(kind)s)
        order by s.project, s.namespace, s.statement_id 
        """

# 조건(project, access, kind)과 상관없이 이 이름의 테이블이 코퍼스에 있는지. found=false 의 뜻을 둘로 나눌 때 쓴다
EXISTS_QUERY = """
        select exists(select 1
                      from sql_table_refs r
                               join sql_statements s on s.id = r.statement_id
                               join documents d on d.id = s.doc_id
                      where r.table_name = %(table)s
                        and (not %(egress_only)s or d.egress))
        """


def find_table(conn: psycopg.Connection, table: str, project: str | None = None, access: str | None = None,
               egress_only: bool = False, kind: str | None = None) -> dict:
    """egress_only: 외부 전송 가능 문서의 문장만 돌려준다(M4, 외부 LLM 이 부르는 MCP 서버용).
    kind: select | insert | update | delete 중 하나면 그 종류만 돌려준다(M4). "UPDATE 하는 쿼리는?"에 없음을 확정해 답할 수 있다."""
    params = {"table": table.lower(), "project": project, "access": access, "egress_only": egress_only,
              "kind": kind.lower() if kind else None}
    rows = conn.execute(QUERY, params).fetchall()
    cols = ("project", "namespace", "statement_id", "kind", "access", "path", "chunk_key")
    statements = [dict(zip(cols, r, strict=True)) for r in rows]
    # 종류별 개수. 0 인 종류도 넣어 "UPDATE 0건"을 모델이 행을 세지 않고 바로 읽게 한다(11-26 G-1).
    # kind 를 주면 그 종류만 센다. 다른 종류를 0 으로 적으면 "없다"로 잘못 읽힌다
    by_kind = {k: sum(s["kind"] == k for s in statements) for k in KINDS if params["kind"] in (None, k)}
    # found=false 일 때 테이블 자체가 없는지, 테이블은 있는데 조건에 맞는 문장이 없는지 나눈다(11-26 G-1).
    # 모델이 테이블 이름을 지어내 found=false 를 받고 "쿼리가 없다"고 답한 일이 있었다
    exists = bool(statements) or conn.execute(EXISTS_QUERY, params).fetchone()[0]
    return {"table": table.lower(), "found": bool(statements), "table_exists": exists, "count": len(statements),
            "by_kind": by_kind, "statements": statements}