"""DB 쓰기. requests 1행(M1), 에이전트 실행 상태와 승인(M4)."""

import logging
import os
import secrets
import uuid

import psycopg
from psycopg.types.json import Jsonb

log = logging.getLogger(__name__)

REQUEST_COLUMNS = (
    "id", "profile", "model", "mode", "step", "prompt_tokens", "completion_tokens", "reasoning_tokens",
    "ttft_ms", "ttft_content_ms", "total_ms", "tps", "cost_usd", "finish_reason", "status", "error", "egress_dropped", "run_id"
)


async def insert_request(row: dict) -> None:
    """requests 에 1행을 쓴다. DB 가 죽어도 답변 스트림은 끊지 않고 경고 로그만 남긴다."""
    sql = (
        f"insert into requests ({', '.join(REQUEST_COLUMNS)}) "
        f"values ({', '.join(['%s'] * len(REQUEST_COLUMNS))})"
    )
    try:
        # with 블록이 예외 없이 끝나면 커밋된다
        async with await psycopg.AsyncConnection.connect(os.environ["DATABASE_URL"]) as conn:
            await conn.execute(sql, [row.get(c) for c in REQUEST_COLUMNS])
    except (psycopg.Error, KeyError) as e:
        log.warning("requests 기록 실패 id=%s: %s", row.get("id"), e)


async def _conn() -> psycopg.AsyncConnection:
    return await psycopg.AsyncConnection.connect(os.environ["DATABASE_URL"])


class Store:
    """에이전트 실행 상태와 승인(설계서 2-6, 2-8). 요청마다 연결을 열고 닫는다. 테스트는 tests/fakes.py 의 FakeStore 를 쓴다."""

    async def save_run(self, run: dict) -> None:
        async with await _conn() as conn:
            await conn.execute(
                "insert into agent_runs (id, profile, model, state, step, messages, pending) "
                "values (%(id)s, %(profile)s, %(model)s, %(state)s, %(step)s, %(messages)s, %(pending)s) "
                "on conflict (id) do update set state = excluded.state, step = excluded.step, "
                "messages = excluded.messages, pending = excluded.pending, updated_at = now()",
                {**run, "messages": Jsonb(run["messages"]), "pending": Jsonb(run["pending"])})

    async def load_run(self, run_id: uuid.UUID) -> dict | None:
        async with await _conn() as conn:
            row = await (await conn.execute(
                "select id, profile, model, state, step, messages, pending from agent_runs where id = %s",
                (run_id,))).fetchone()
        cols = ("id", "profile", "model", "state", "step", "messages", "pending")
        return dict(zip(cols, row, strict=True)) if row else None

    async def create_approval(self, run_id: uuid.UUID, tool: str, args: dict) -> uuid.UUID:
        approval_id = uuid.uuid4()
        async with await _conn() as conn:
            await conn.execute("insert into approvals (id, run_id, tool, args, status) values (%s, %s, %s, %s, 'pending')",
                               (approval_id, run_id, tool, Jsonb(args)))
        return approval_id

    async def decide(self, approval_id: uuid.UUID, decision: str, note: str | None) -> dict | None:
        """pending 인 승인만 바꾼다. 이미 결정된 승인이면 None(API 가 409 로 알린다). 승인이면 1회용 토큰을 만든다.
        조건(status = 'pending')을 update 문 안에 두어, 같은 승인에 요청 두 개가 동시에 와도 하나만 바뀐다."""
        status = "approved" if decision == "approve" else "rejected"
        token = secrets.token_urlsafe(24) if status == "approved" else None
        async with await _conn() as conn:
            row = await (await conn.execute(
                "update approvals set status = %s, token = %s, note = %s, decided_at = now() "
                "where id = %s and status = 'pending' returning run_id, tool, args, status, token, note",
                (status, token, note, approval_id))).fetchone()
        cols = ("run_id", "tool", "args", "status", "token", "note")
        return dict(zip(cols, row, strict=True)) if row else None

    async def exists(self, approval_id: uuid.UUID) -> bool:
        async with await _conn() as conn:
            return await (await conn.execute("select 1 from approvals where id = %s", (approval_id,))).fetchone() is not None

    async def pending(self) -> list[dict]:
        async with await _conn() as conn:
            rows = await (await conn.execute(
                "select id, run_id, tool, args, created_at from approvals where status = 'pending' order by created_at")).fetchall()
        return [{"id": str(r[0]), "run_id": str(r[1]), "tool": r[2], "args": r[3], "created_at": r[4].isoformat()} for r in rows]