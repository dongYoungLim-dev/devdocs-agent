"""M2 임베딩: 아직 벡터가 없는 청크를 bge-m3 로 임베딩하고 HNSW 색인을 만든다.

실행: uv run python scripts/embed.py   (scripts/ingest.py 다음에)
"""

import asyncio
import os
import sys
import time
from pathlib import Path

import psycopg
from dotenv import load_dotenv

from devdocs_agent.llm.profiles import resolve_embed
from devdocs_agent.rag.embed import embed_all

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    load_dotenv(ROOT / ".env")
    t0 = time.perf_counter()
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        n = asyncio.run(embed_all(conn, resolve_embed()))
        left = conn.execute("select count(*) from chunks where embedding is null").fetchone()[0]
    print(f"임베딩 {n}개, 비어 있는 청크 {left}개, {time.perf_counter() - t0:.0f}초")
    return 0 if left == 0 else 1


if __name__ == "__main__":
    sys.exit(main())