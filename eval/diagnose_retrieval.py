"""검색 진단: 정답 청크가 몇 위에 있는지 문항별로 본다. Recall@10 은 "10위 안에 있나"만 말하고, 11위인지 300위인지는 말하지 않는다.

실행: uv run python eval/diagnose_retrieval.py                    # retrieval.v1, 모든 출처에서 찾는다
      uv run python eval/diagnose_retrieval.py --set …/retrieval.v2.jsonl --scoped   # 문항의 scope 안에서 찾는다
출력: 문항 id 와 순위(숫자)뿐이다. 질문과 청크 본문은 찍지 않는다
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv

from devdocs_agent.llm.profiles import resolve_embed
from devdocs_agent.rag.search import Searcher

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics
from check_gold import load_set

ROOT = Path(__file__).resolve().parent.parent
DEPTH = 200  # 이 순위까지 본다. 그 밖은 "없음"으로 센다
BUCKETS = ((5, "1~5"), (10, "6~10"), (20, "11~20"), (50, "21~50"), (DEPTH, f"51~{DEPTH}"))


def bucket(rank: int | None) -> str:
    return next((name for top, name in BUCKETS if rank and rank <= top), "없음")


async def run(conn, items: list[dict], scoped: bool) -> list[dict]:
    searcher = Searcher(conn, resolve_embed())
    rows = []
    for q in items:
        gold, sources = set(q["gold"]), (q.get("scope") if scoped else None)
        row = {"id": q["id"], "group": q["group"]}
        for mode in ("s2", "s1"):
            hits = await searcher.search(q["question"], mode, DEPTH, sources)
            row[mode] = metrics.first_hit_rank([h.canonical_key for h in hits], gold)
            if mode == "s2":  # 상위 10개 중 정답과 같은 출처에서 온 청크 수. 적으면 다른 출처가 자리를 차지한 것이다
                gold_sources = {searcher.source_of[k] for k in gold}
                row["same"] = sum(searcher.source_of[h.chunk_key] in gold_sources for h in hits[:10])
        rows.append(row)
    return rows


def report(rows: list[dict]) -> str:
    lines = ["| 문항 | 벡터(s2) 순위 | BM25(s1) 순위 | 상위 10 중 정답 출처 |", "|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['s2'] or '없음'} | {r['s1'] or '없음'} | {r['same']}/10 |" for r in rows]
    names = [name for _, name in BUCKETS] + ["없음"]
    lines += ["", "| 첫 정답 순위 | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for mode, label in (("s2", "벡터(s2)"), ("s1", "BM25(s1)")):
        counts = [sum(bucket(r[mode]) == n for r in rows) for n in names]
        lines.append(f"| {label} | " + " | ".join(str(c) for c in counts) + " |")
    either = sum(1 for r in rows if (r["s2"] and r["s2"] <= 10) or (r["s1"] and r["s1"] <= 10))
    lines += ["", f"둘 중 하나라도 10위 안: {either}/{len(rows)} (두 검색을 완벽하게 합쳤을 때의 상한)"]
    return "\n".join(lines)


def main() -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=str(Path(os.environ["PRIVATE_DIR"]) / "sets/retrieval.v1.jsonl"))
    ap.add_argument("--scoped", action="store_true", help="문항의 scope(출처 목록) 안에서만 찾는다")
    args = ap.parse_args()
    items = [q for q in load_set(Path(args.set)) if q.get("answerable", True)]
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        rows = asyncio.run(run(conn, items, args.scoped))
    print(f"{Path(args.set).name}, 답 있는 문항 {len(rows)}개, 범위 {'문항의 scope' if args.scoped else '모든 출처'}", report(rows), sep="\n\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
