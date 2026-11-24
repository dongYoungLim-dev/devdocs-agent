"""구조 계층: 테이블을 쓰는 SQL 문장을 확정해서 돌려준다. 순위가 없고, 없으면 found=false 다(설계서 2-9)."""

import psycopg

QUERY = """
        select s.project, s.namespace, s.statement_id, s.kind, r.access, d.path, s.chunk_key
        from sql_table_refs r
                 join sql_statements s on s.id = r.statement_id
                 join documents d on d.id = s.doc_id
        where r.table_name = %(table)s
          and (%(project)s::text is null or s.project = %(project)s)
          and (%(access)s::text is null or r.access = %(access)s)
        order by s.project, s.namespace, s.statement_id 
        """


def find_table(conn: psycopg.Connection, table: str, project: str | None = None, access: str | None = None) -> dict:
    rows = conn.execute(QUERY, {"table": table.lower(), "project": project, "access": access}).fetchall()
    cols = ("project", "namespace", "statement_id", "kind", "access", "path", "chunk_key")
    statements = [dict(zip(cols, r, strict=True)) for r in rows]
    return {"table": table.lower(), "found": bool(statements), "count": len(statements), "statements": statements}