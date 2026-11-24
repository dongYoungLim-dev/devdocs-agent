"""청크 임베딩 적재. 대표 문서 청크만 bge-m3 로 임베딩하고, 사본 청크는 대표 청크의 벡터를 복사한다."""

import psycopg
from pgvector.psycopg import register_vector

from devdocs_agent.llm import client
from devdocs_agent.llm.profiles import EmbedTarget

BATCH = 32


def embed_text(header: str, text: str) -> str:
    return f"{header}\n{text}"  # header 를 붙여 "어느 문서의 어느 부분"인지도 벡터에 담는다


async def embed_all(conn: psycopg.Connection, target: EmbedTarget) -> int:
    """이벤트 루프 하나 안에서 끝까지 돈다. client.py 는 AsyncOpenAI 를 재사용하는데, 그 연결은 처음 만든 루프에
    묶여 있어서 묶음마다 asyncio.run() 을 부르면 두 번째부터 'Event loop is closed' 가 난다(11-20 실제로 겪음)."""
    register_vector(conn)
    todo = conn.execute("select id, header, text from chunks where embedding is null and chunk_key = canonical_key "
                        "order by id").fetchall()
    for i in range(0, len(todo), BATCH):
        batch = todo[i: i + BATCH]
        vecs = await client.embed(target, [embed_text(h, t) for _, h, t in batch])
        with conn.cursor() as cur:
            cur.executemany("update chunks set embedding = %s where id = %s",
                            [(v, cid) for (cid, _, _), v in zip(batch, vecs, strict=True)])
        conn.commit()
    # 사본 청크: 대표 청크의 벡터를 그대로 쓴다(같은 내용이라 다시 계산하지 않는다)
    conn.execute("""update chunks c set embedding = k.embedding from chunks k
                    where c.canonical_key = k.chunk_key and c.chunk_key <> c.canonical_key and c.embedding is null""")
    # 대량으로 넣은 뒤에 HNSW 색인을 만든다
    conn.execute("create index if not exists chunks_embedding_hnsw on chunks using hnsw (embedding vector_cosine_ops)")
    conn.commit()
    return len(todo)