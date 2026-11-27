"""MCP 서버 devdocs-tools(설계서 2-9). 도구 7종을 stdio 로 내놓는다.

실행: uv run python -m devdocs_agent.mcp_server.server            # 로컬 에이전트용(모든 출처)
      uv run python -m devdocs_agent.mcp_server.server --external # 외부 LLM(Claude Code 등)용. egress=false 내용을 돌려주지 않는다
"""

import argparse
import json
import os

import mcp_types as types
import numpy as np
import psycopg
from dotenv import load_dotenv
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pgvector.psycopg import register_vector

from devdocs_agent import policy
from devdocs_agent.llm import client
from devdocs_agent.llm.profiles import ROOT, resolve_embed
from devdocs_agent.structure import component_api as comp
from devdocs_agent.structure import sql_index

INSTRUCTIONS = """개발 문서(디자인 시스템, 하네스, 앱 SQL) 검색기다. 성질이 다른 두 계층이 있다.
- 구조 계층(find_table, get_statement, component_api, token_lookup): 인덱스를 그대로 조회한다. found=false 면 코퍼스에 없다는 뜻이니 비슷한 것을 대신 답하지 않는다.
- 본문 계층(search_docs, read_doc): 순위 검색이다. 0건이어도 없다는 뜻이 아니다. 이름을 모를 때 쓴다.
- create_github_issue 는 외부에 남는 작업이라 사람 승인이 있어야 실행된다."""
READ = types.ToolAnnotations(readOnlyHint=True)
# search_docs 설명. 출처 이름은 서버를 띄울 때 DB 에서 읽어 채운다(코퍼스가 바뀌어도 설명을 손으로 고치지 않는다)
SEARCH_DOCS = """문서 본문을 뜻으로 찾는다(벡터 검색). 결과마다 청크 키, 제목 줄, 본문을 준다. 순위 검색이라 0건이어도 없다는 뜻이 아니다.
sources 에 출처 이름을 주면 그 출처 안에서만 찾는다. 질문이 어느 프로젝트나 문서 묶음을 가리키면 넣는다. 모르면 비운다.
출처 이름: {names}"""
TABLE_ROWS = 15  # find_table 결과가 길면 앞 15행과 총 건수만 돌려준다. 15행 결과가 약 3,300자로 호스트 상한(4,000자) 안에 든다(11-26 잼)
ROW_KEYS = ("project", "namespace", "statement_id", "kind", "access")  # 행마다 넣는 칸. 경로와 원문은 get_statement 로 본다


def consume_token(conn: psycopg.Connection, token: str, tool: str, args: dict) -> str | None:
    """승인된 1회용 토큰을 쓴다. 같은 도구, 같은 인자로 승인된 것만 받고, 쓰면 executed 로 바꾼다. 승인 id 또는 None.
    한 문장으로 바꾸므로 같은 토큰으로 두 번 와도 두 번째는 None 이다."""
    row = conn.execute("update approvals set status = 'executed' where token = %s and status = 'approved' "
                       "and tool = %s and args = %s::jsonb returning id", (token, tool, json.dumps(args))).fetchone()
    return str(row[0]) if row else None


def build(conn: psycopg.Connection, external: bool = False) -> MCPServer:
    """external=True 면 외부 전송 불가(egress=false) 문서의 내용을 어떤 도구로도 돌려주지 않는다(설계서 v0.3)."""
    srv = MCPServer("devdocs-tools", instructions=INSTRUCTIONS)
    egress_sql = " and d.egress" if external else ""
    # 모델이 고를 수 있는 출처 이름. 외부 모드에서는 돌려줄 문서가 하나도 없는 출처(전송 불가)를 이름부터 뺀다
    names = [r[0] for r in conn.execute("select s.name from sources s where exists (select 1 from documents d "
                                        f"where d.source_id = s.id{egress_sql}) order by s.id").fetchall()] if conn else []

    @srv.tool(annotations=READ, description=SEARCH_DOCS.format(names=", ".join(names) or "(없음)"))
    async def search_docs(query: str, k: int = 5, sources: list[str] | None = None) -> dict:
        if unknown := sorted(set(sources or []) - set(names)):  # 임베딩을 부르기 전에 본다. 없는 이름으로 0건을 주면 "없다"로 읽힌다
            return {"query": query, "hits": [], "note": f"없는 출처 이름: {', '.join(unknown)}. 쓸 수 있는 이름: {', '.join(names)}"}
        qvec = np.array((await client.embed(resolve_embed(), [query], mode="embed_query"))[0])
        source_sql, args = (" and s.name = any(%s)", (sources, qvec, min(k, 10))) if sources else ("", (qvec, min(k, 10)))
        rows = conn.execute(
            "select c.chunk_key, c.header, c.text from chunks c join documents d on d.id = c.doc_id "
            "join sources s on s.id = d.source_id "
            f"where c.embedding is not null and c.chunk_key = c.canonical_key{egress_sql}{source_sql} "
            "order by c.embedding <=> %s limit %s", args).fetchall()
        return {"query": query, "sources": sources or "all", "hits": [{"chunk_key": r[0], "header": r[1], "text": r[2]} for r in rows]}

    @srv.tool(annotations=READ)
    def read_doc(source: str, path: str, section: str | None = None) -> dict:
        """문서 하나를 읽는다. section 을 주면 제목 줄에 그 글자가 든 청크만, 없으면 문서 전문을 준다."""
        doc = conn.execute("select d.id, d.body from documents d join sources s on s.id = d.source_id "
                           f"where s.name = %s and d.path = %s{egress_sql}", (source, path)).fetchone()
        if not doc:
            return {"source": source, "path": path, "found": False}
        if section is None:
            return {"source": source, "path": path, "found": True, "text": doc[1]}
        rows = conn.execute("select header, text from chunks where doc_id = %s and header ilike %s order by ord",
                            (doc[0], f"%{section}%")).fetchall()
        return {"source": source, "path": path, "found": bool(rows), "sections": [{"header": h, "text": t} for h, t in rows]}

    @srv.tool(annotations=READ)
    def find_table(table: str, project: str | None = None, access: str | None = None, kind: str | None = None) -> dict:
        """테이블을 읽거나(read) 쓰는(write) SQL 문장 목록을 확정해서 준다. found=false 면 코퍼스에 없다.
        table 은 DB 의 실제 테이블 이름(영문, 예: app_user)이다. 이름을 모르면 search_docs 로 먼저 찾는다.
        kind(select, insert, update, delete)를 주면 그 종류만 준다. 예: UPDATE 문을 물으면 kind="update".
        by_kind 는 조건에 맞는 문장의 종류별 개수다. 0 이면 그 종류의 문장이 없다.
        table_exists=false 면 그런 이름의 테이블이 없고, true 인데 found=false 면 테이블은 있지만 조건에 맞는 문장이 없다."""
        r = sql_index.find_table(conn, table, project, access, egress_only=external, kind=kind)
        rows = [{k: s[k] for k in ROW_KEYS} for s in r["statements"][:TABLE_ROWS]]
        out = {"table": r["table"], "found": r["found"], "table_exists": r["table_exists"], "count": r["count"],
               "by_kind": r["by_kind"], "statements": rows}
        if not r["table_exists"]:
            out["note"] = (f"{r['table']} 라는 테이블은 코퍼스에 없다. 질문에 나온 이름이 아니라 추측한 이름이면 "
                           "search_docs 로 실제 테이블 이름을 찾는다")
        elif not r["found"]:
            out["note"] = f"{r['table']} 테이블은 있지만 주어진 조건에 맞는 문장이 없다. 이것으로 없다는 것이 확정된다"
        if r["count"] > TABLE_ROWS:
            # 일부만 보면 모델이 "놓친 게 있다"며 같은 확인을 되풀이한다(11-26 G-1). 좁히는 방법을 같이 알린다
            out["note"] = f"총 {r['count']}건 중 {TABLE_ROWS}건만 보인다. access(read, write)나 project 로 좁혀 다시 부르면 나머지를 볼 수 있다"
        return out

    @srv.tool(annotations=READ)
    def get_statement(project: str, namespace: str, statement_id: str) -> dict:
        """SQL 문장 하나의 원문을 준다. find_table 결과의 project, namespace, statement_id 를 그대로 넣는다."""
        row = conn.execute("select s.kind, s.sql_text, d.path from sql_statements s join documents d on d.id = s.doc_id "
                           f"where s.project = %s and s.namespace = %s and s.statement_id = %s{egress_sql}",
                           (project, namespace, statement_id)).fetchone()
        if not row:
            return {"found": False}
        return {"found": True, "kind": row[0], "sql": row[1], "path": row[2]}

    # 컴포넌트와 토큰은 모두 design-system(외부 전송 가능) 출처라 거르지 않는다(11-25 확인)
    @srv.tool(annotations=READ)
    def component_api(name: str) -> dict:
        """디자인 시스템 컴포넌트의 props(이름, 타입, 기본값, 설명)를 준다. found=false 면 그런 컴포넌트가 없다."""
        return comp.component_api(conn, name)

    @srv.tool(annotations=READ)
    def token_lookup(name_or_value: str) -> dict:
        """디자인 토큰을 이름 일부나 값으로 찾는다. 테마마다 값이 다르면 테마별로 준다."""
        return comp.token_lookup(conn, name_or_value)

    @srv.tool(annotations=types.ToolAnnotations(destructiveHint=True, openWorldHint=True))
    def create_github_issue(repo: str, title: str, body: str, approval_token: str = "") -> dict:
        """GitHub 저장소에 이슈를 만든다. 외부에 남는 작업이라 사람 승인이 필요하다. approval_token 은 호스트가 넣는다."""
        # 서버 쪽 두 번째 겹: 호스트가 승인을 빠뜨려도 여기서 막는다(설계서 2-6)
        if not approval_token:
            raise ToolError("승인 토큰이 없다. 사람 승인 없이는 실행하지 않는다")
        if repo not in policy.load()["github"]["allowed_repos"]:
            raise ToolError(f"허용 목록 밖 저장소다: {repo}")
        approval_id = consume_token(conn, approval_token, "create_github_issue", {"repo": repo, "title": title, "body": body})
        if approval_id is None:
            raise ToolError("승인 토큰이 맞지 않거나 이미 썼다")
        if os.getenv("GITHUB_DRY_RUN", "true").lower() != "true":
            raise ToolError("M4 는 dry-run 만 지원한다(GITHUB_DRY_RUN=true)")
        conn.execute("insert into issue_outbox (repo, title, body, approval_id) values (%s, %s, %s, %s)",
                     (repo, title, body, approval_id))
        return {"ok": True, "dry_run": True, "approval_id": approval_id}

    return srv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--external", action="store_true", help="외부 LLM 용. egress=false 내용을 돌려주지 않는다")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    conn = psycopg.connect(os.environ["DATABASE_URL"], autocommit=True)  # 쓰는 곳(토큰, 보관함)은 한 문장씩이라 바로 커밋한다
    register_vector(conn)
    build(conn, args.external).run()  # 기본 전송은 stdio. 로그는 stderr 로 나가 프로토콜 출력과 섞이지 않는다


if __name__ == "__main__":
    main()
