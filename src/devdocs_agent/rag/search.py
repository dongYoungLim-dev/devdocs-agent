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


class Searcher:
    """검색을 시작할 때 DB 의 청크를 읽어 BM25 색인 세 벌을 메모리에 만든다(몇 초)."""

    def __init__(self, conn: psycopg.Connection, embed_target: EmbedTarget):
        register_vector(conn)
        self.conn, self.embed_target = conn, embed_target
        self.lock = threading.Lock()  # 동기 연결 하나를 여러 요청이 나눠 쓴다. 한 번에 한 쿼리만 보낸다
        rows = conn.execute(
            "select chunk_key, canonical_key, header, text, egress, est_tokens from chunks order by id").fetchall()
        self.meta = {r[0]: r for r in rows}
        canon = [r for r in rows if r[0] == r[1]]
        self.bm25_plain_all = bm25.BM25Index([r[0] for r in rows], [tokenize_plain(r[3]) for r in rows])
        self.bm25_rich = bm25.BM25Index([r[0] for r in canon], [tokenize(r[2] + "\n" + r[3]) for r in canon])
        self.bm25_rich_all = bm25.BM25Index([r[0] for r in rows], [tokenize(r[2] + "\n" + r[3]) for r in rows])

    def dense(self, qvec, k: int, folded: bool) -> list[str]:
        sql = ("select chunk_key from chunks where embedding is not null"
               + (" and chunk_key = canonical_key" if folded else "")
               + " order by embedding <=> %s limit %s")
        with self.lock:
            return [r[0] for r in self.conn.execute(sql, (qvec, k)).fetchall()]

    async def search(self, query: str, mode: str, k: int = 10) -> list[Hit]:
        """async 인 이유: 질문 임베딩(client.embed)이 async 이고, M3 에서 FastAPI 안에서 부르기 때문이다.
        스크립트에서는 asyncio.run() 을 한 번만 부르고 그 안에서 여러 질문을 돈다(embed.py 와 같은 이유)."""
        if mode == "s0":
            ranked = self.bm25_plain_all.search(tokenize_plain(query), k)
        elif mode == "s1":
            ranked = self.bm25_rich.search(tokenize(query), k)
        else:
            folded = mode != "s4dup"
            # pgvector 어댑터는 numpy 배열을 vector 로 바꾼다. 파이썬 리스트는 double precision[] 이 되어 <=> 가 없다
            qvec = np.array((await client.embed(self.embed_target, [query], mode="embed_query"))[0])
            # DB 조회는 동기 연결이라 별도 스레드에서 한다. FastAPI 이벤트 루프가 그동안 다른 요청을 받는다
            dense_keys = await asyncio.to_thread(self.dense, qvec, CANDIDATES if mode != "s2" else k, folded)
            if mode == "s2":
                ranked = [(key, 1.0 / r) for r, key in enumerate(dense_keys, 1)]
            else:
                index = self.bm25_rich if folded else self.bm25_rich_all
                bm25_keys = [key for key, _ in index.search(tokenize(query), CANDIDATES)]
                fused = rrf(bm25_keys, dense_keys)
                # 리랭커는 몇 초 걸리는 동기 계산이라 별도 스레드에서 돌린다(이벤트 루프를 막지 않게)
                ranked = fused if mode == "s3" else await asyncio.to_thread(
                    rerank.rerank, query, [(key, self.meta[key][2] + "\n" + self.meta[key][3]) for key, _ in fused])
        hits = []
        for key, score in ranked[:k]:
            _, canonical, header, text, egress, est = self.meta[key]
            hits.append(Hit(key, canonical, header, score, egress, text, est or 0))
        return hits