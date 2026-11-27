"""본문 계층 검색. 설계서 4-3 의 비교 설정 S0~S4-dup 을 이름 하나로 고른다.

| 설정    | 후보                                   | 사본 접기 |
|---------|----------------------------------------|-----------|
| s0      | BM25(공백 토큰화, header 없음)          | 안 함     |
| s1      | BM25(kiwi + 식별자 분해 + header)       | 함        |
| s2      | dense(bge-m3, pgvector HNSW)            | 함        |
| s3      | s1 상위 50 + s2 상위 50 → RRF           | 함        |
| s4      | s3 → 리랭커                             | 함        |
| s4dup   | s4 와 같고 사본 접기만 끔               | 안 함     |
"""

import asyncio
import threading
from dataclasses import dataclass

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from devdocs_agent.llm import client
from devdocs_agent.llm.profiles import EmbedTarget
from devdocs_agent.rag import bm25, rerank
from devdocs_agent.rag.fuse import rrf
from devdocs_agent.rag.tokenize import tokenize, tokenize_plain

MODES = ("s0", "s1", "s2", "s3", "s4", "s4dup")
CANDIDATES = 50


@dataclass
class Hit:
    chunk_key: str
    canonical_key: str  # 평가는 이 키로 gold 와 맞춘다(사본 적중 = 대표 청크 적중)
    header: str
    score: float
    egress: bool  # M3 에서 외부 프로필이 이 값으로 거른다
    text: str = ""  # 프롬프트에 넣을 본문(M3)
    est_tokens: int = 0  # 토큰 예산 계산용 추정값(M3)


class UnknownSource(ValueError):
    """sources 에 적재되지 않은 출처 이름이 들었다. 메시지에 쓸 수 있는 이름을 싣는다."""


def keep_sources(ranked: list[tuple[str, float]], source_of: dict[str, str], sources: list[str] | None,
                 k: int) -> list[tuple[str, float]]:
    """순위 목록에서 sources 에 든 출처의 청크만 순서대로 k 개 남긴다. sources 가 비면 앞 k 개를 그대로 준다."""
    if not sources:
        return ranked[:k]
    allowed = set(sources)
    return [(key, score) for key, score in ranked if source_of[key] in allowed][:k]


class Searcher:
    """검색을 시작할 때 DB 의 청크를 읽어 BM25 색인 세 벌을 메모리에 만든다(몇 초)."""

    def __init__(self, conn: psycopg.Connection, embed_target: EmbedTarget):
        register_vector(conn)
        self.conn, self.embed_target = conn, embed_target
        self.lock = threading.Lock()  # 동기 연결 하나를 여러 요청이 나눠 쓴다. 한 번에 한 쿼리만 보낸다
        rows = conn.execute(
            "select c.chunk_key, c.canonical_key, c.header, c.text, c.egress, c.est_tokens, s.name from chunks c "
            "join documents d on d.id = c.doc_id join sources s on s.id = d.source_id order by c.id").fetchall()
        self.meta = {r[0]: r[:6] for r in rows}
        self.source_of = {r[0]: r[6] for r in rows}  # 청크 키 → 출처 이름. 출처로 좁힐 때 쓴다
        self.source_names = sorted(set(self.source_of.values()))
        canon = [r for r in rows if r[0] == r[1]]
        self.bm25_plain_all = bm25.BM25Index([r[0] for r in rows], [tokenize_plain(r[3]) for r in rows])
        self.bm25_rich = bm25.BM25Index([r[0] for r in canon], [tokenize(r[2] + "\n" + r[3]) for r in canon])
        self.bm25_rich_all = bm25.BM25Index([r[0] for r in rows], [tokenize(r[2] + "\n" + r[3]) for r in rows])

    def dense(self, qvec, k: int, folded: bool, sources: list[str] | None = None) -> list[str]:
        """sources 를 주면 그 출처의 문서에 든 청크 안에서만 가까운 순서로 k 개를 고른다(먼저 거르고 그 안에서 순위를 매긴다)."""
        sql = ("select chunk_key from chunks where embedding is not null"
               + (" and chunk_key = canonical_key" if folded else "")
               + (" and doc_id in (select d.id from documents d join sources s on s.id = d.source_id"
                  " where s.name = any(%s))" if sources else "")
               + " order by embedding <=> %s limit %s")
        args = (sources, qvec, k) if sources else (qvec, k)
        with self.lock:
            return [r[0] for r in self.conn.execute(sql, args).fetchall()]

    def bm25_ranked(self, index: bm25.BM25Index, tokens: list[str], k: int, sources: list[str] | None) -> list[tuple[str, float]]:
        """BM25 색인은 출처를 모른다. 좁힐 때는 색인 전체의 순위를 받은 뒤 그 출처의 청크만 k 개 남긴다."""
        ranked = index.search(tokens, len(index.keys) if sources else k)
        return keep_sources(ranked, self.source_of, sources, k)

    async def search(self, query: str, mode: str, k: int = 10, sources: list[str] | None = None) -> list[Hit]:
        """async 인 이유: 질문 임베딩(client.embed)이 async 이고, M3 에서 FastAPI 안에서 부르기 때문이다.
        스크립트에서는 asyncio.run() 을 한 번만 부르고 그 안에서 여러 질문을 돈다(embed.py 와 같은 이유).
        sources: 출처 이름 목록. 주면 그 출처 안에서만 찾는다. None 이나 빈 목록이면 모든 출처에서 찾는다."""
        sources = sources or None
        if unknown := sorted(set(sources or []) - set(self.source_names)):
            raise UnknownSource(f"없는 출처: {', '.join(unknown)}. 쓸 수 있는 이름: {', '.join(self.source_names)}")
        if mode == "s0":
            ranked = self.bm25_ranked(self.bm25_plain_all, tokenize_plain(query), k, sources)
        elif mode == "s1":
            ranked = self.bm25_ranked(self.bm25_rich, tokenize(query), k, sources)
        else:
            folded = mode != "s4dup"
            # pgvector 어댑터는 numpy 배열을 vector 로 바꾼다. 파이썬 리스트는 double precision[] 이 되어 <=> 가 없다
            qvec = np.array((await client.embed(self.embed_target, [query], mode="embed_query"))[0])
            # DB 조회는 동기 연결이라 별도 스레드에서 한다. FastAPI 이벤트 루프가 그동안 다른 요청을 받는다
            dense_keys = await asyncio.to_thread(self.dense, qvec, CANDIDATES if mode != "s2" else k, folded, sources)
            if mode == "s2":
                ranked = [(key, 1.0 / r) for r, key in enumerate(dense_keys, 1)]
            else:
                index = self.bm25_rich if folded else self.bm25_rich_all
                bm25_keys = [key for key, _ in self.bm25_ranked(index, tokenize(query), CANDIDATES, sources)]
                fused = rrf(bm25_keys, dense_keys)
                # 리랭커는 몇 초 걸리는 동기 계산이라 별도 스레드에서 돌린다(이벤트 루프를 막지 않게)
                ranked = fused if mode == "s3" else await asyncio.to_thread(
                    rerank.rerank, query, [(key, self.meta[key][2] + "\n" + self.meta[key][3]) for key, _ in fused])
        hits = []
        for key, score in ranked[:k]:
            _, canonical, header, text, egress, est = self.meta[key]
            hits.append(Hit(key, canonical, header, score, egress, text, est or 0))
        return hits