"""적재 결과를 DB 에 쓴다. 적재는 매번 전부 지우고 다시 넣는다(코퍼스가 작아 몇십 초면 끝난다)."""

import json

import psycopg

RESET = "truncate sources, documents, chunks, sql_statements, sql_table_refs, components, tokens restart identity cascade"


def reset(conn: psycopg.Connection) -> None:
    conn.execute(RESET)


def insert_source(conn, src) -> int:
    return conn.execute(
        "insert into sources (name, kind, root, egress, commit_sha, dirty) values (%s, %s, %s, %s, %s, %s) returning id",
        (src.name, src.kind, str(src.root), src.egress, src.commit_sha, src.dirty)).fetchone()[0]


def insert_document(conn, source_id: int, path: str, doc_type: str, body: str, sha256: str, egress: bool) -> int:
    return conn.execute(
        "insert into documents (source_id, path, doc_type, body, sha256, egress) values (%s, %s, %s, %s, %s, %s) returning id",
        (source_id, path, doc_type, body, sha256, egress)).fetchone()[0]


def set_canonical(conn, doc_id: int, canonical_id: int) -> None:
    conn.execute("update documents set canonical_id = %s where id = %s", (canonical_id, doc_id))


def insert_chunks(conn, rows: list[tuple]) -> None:
    """rows: (doc_id, chunk_key, canonical_key, ord, header, text, est_tokens, egress)"""
    with conn.cursor() as cur:
        cur.executemany(
            "insert into chunks (doc_id, chunk_key, canonical_key, ord, header, text, est_tokens, egress) "
            "values (%s, %s, %s, %s, %s, %s, %s, %s)", rows)


def insert_statement(conn, doc_id: int, project: str, st, chunk_key: str) -> None:
    sid = conn.execute(
        "insert into sql_statements (doc_id, project, namespace, statement_id, kind, sql_text, chunk_key) "
        "values (%s, %s, %s, %s, %s, %s, %s) returning id",
        (doc_id, project, st.namespace, st.statement_id, st.kind, st.sql, chunk_key)).fetchone()[0]
    with conn.cursor() as cur:
        cur.executemany("insert into sql_table_refs (statement_id, table_name, access) values (%s, %s, %s)",
                        [(sid, t, a) for t, a in st.tables.items()])


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)


def insert_component(conn, doc_id: int, path: str, comp: dict) -> None:
    conn.execute("insert into components (name, file_path, summary, props, doc_id) values (%s, %s, %s, %s, %s) "
                 "on conflict (name) do nothing", (comp["name"], path, comp["summary"], json.dumps(comp["props"],
                                                                                                   ensure_ascii=False), doc_id))


def insert_tokens(conn, doc_id: int, theme: str, rows: list[dict]) -> None:
    with conn.cursor() as cur:
        cur.executemany("insert into tokens (name, theme, value, type, doc, doc_id) values (%s, %s, %s, %s, %s, %s) "
                        "on conflict do nothing", [(r["name"], theme, r["value"], r["type"], r["doc"], doc_id)
                                                   for r in rows])