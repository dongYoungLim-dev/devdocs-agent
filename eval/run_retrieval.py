"""검색 비교(설계서 4-3 ①): S0~S4-dup × 문항, 그리고 SQL 묶음의 본문 검색 대 find_table.

실행: uv run python eval/run_retrieval.py --all
결과: 표는 화면, 문항별 원본은 $PRIVATE_DIR/results/retrieval-YYYYMMDD-HHMM.jsonl (커밋하지 않는다)
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import psycopg
from dotenv import load_dotenv

from devdocs_agent.llm.profiles import resolve_embed
from devdocs_agent.rag.search import MODES, Searcher
from devdocs_agent.structure.sql_index import find_table

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics  # eval/ 는 패키지가 아니라서 같은 폴더의 모듈을 경로를 더해 가져온다
from check_gold import load_set

ROOT = Path(__file__).resolve().parent.parent
K = 10
SCOPED = "+scope"  # 설정 이름 뒤에 붙으면 문항의 scope(출처 목록) 안에서만 찾은 결과다


async def run(conn, items: list[dict], modes: list[str]) -> list[dict]:
    searcher = Searcher(conn, resolve_embed())
    rows = []
    for q in items:
        for mode in modes:
            t0 = time.perf_counter()
            # scope 가 빈 문항은 범위를 모르는 질문이다. "+scope" 설정에서도 모든 출처에서 찾는다
            sources = q.get("scope") if mode.endswith(SCOPED) else None
            hits = await searcher.search(q["question"], mode.removesuffix(SCOPED), K, sources)
            ms = round((time.perf_counter() - t0) * 1000)
            ranked, gold = [h.canonical_key for h in hits], set(q["gold"])
            row = {"id": q["id"], "group": q["group"], "tags": q.get("tags", []), "mode": mode, "ms": ms,
                   "answerable": q.get("answerable", True), "ranked": ranked}
            if row["answerable"]:
                row |= {"r5": metrics.recall_at(ranked, gold, 5), "r10": metrics.recall_at(ranked, gold, 10),
                        "mrr": metrics.mrr(ranked, gold), "ndcg": metrics.ndcg_at(ranked, gold),
                        "set_recall10": metrics.set_scores(set(ranked), gold)[1]}
            rows.append(row)
        if  q.get("table"):
            r = find_table(conn, q["table"], q.get("project"), q.get("access"))
            found = {s["chunk_key"] for s in r["statements"]}
            p, rc = metrics.set_scores(found, set(q["gold"]))
            rows.append({"id": q["id"], "group": q["group"], "tags": q.get("tags", []), "mode": "find_table",
                         "answerable": q.get("answerable", True), "found": r["found"], "precision": p, "set_recall": rc})
        print(f"  {q['id']} 끝", file=sys.stderr)
    return rows


def table(rows: list[dict], modes: list[str]) -> str:
    lines = ["| 설정 | 문항 | Recall@5 | Recall@10 | MRR | nDCG@10 | 지연 p50 | 지연 p95 |", "|---|---|---|---|---|---|---|---|"]
    for mode in modes:
        rs = [r for r in rows if r["mode"] == mode and r["answerable"]]
        ms = [r["ms"] for r in rows if r["mode"] == mode]
        avg = lambda k, rs=rs: sum(r[k] for r in rs) / len(rs) if rs else 0
        hit5 = sum(r["r5"] for r in rs)
        lines.append(f"| {mode} | {len(rs)} | {avg('r5'):.2f} ({hit5:.0f}/{len(rs)}) | {avg('r10'):.2f} | "
                     f"{avg('mrr'):.2f} | {avg('ndcg'):.2f} | {metrics.percentile(ms, 50):.0f}ms | "
                     f"{metrics.percentile(ms, 95):.0f}ms |")
    return "\n".join(lines)


def group_table(rows: list[dict], modes: list[str]) -> str:
    groups = sorted({r["group"] for r in rows if r["answerable"]} | {"copy"})
    lines = ["| 설정 | " + " | ".join(groups) + " |", "|---" * (len(groups) + 1) + "|"]
    for mode in modes:
        cells = []
        for g in groups:
            rs = [r for r in rows if r["mode"] == mode and r["answerable"]
                  and (r["group"] == g or (g == "copy" and "copy" in r["tags"]))]
            cells.append(f"{sum(r['r10'] for r in rs):.0f}/{len(rs)}" if rs else "-")
        lines.append(f"| {mode} | " + " | ".join(cells) + " |")
    return "Recall@10 묶음별(적중/문항)\n" + "\n".join(lines)


def sql_table(rows: list[dict]) -> str:
    """SQL 묶음: 같은 문항을 본문 검색(상위 10의 집합 재현율)과 find_table(정밀도, 재현율)로 비교."""
    ids = sorted({r["id"] for r in rows if r["mode"] == "find_table"})
    lines = ["| 문항 | s4 집합 재현율(상위 10) | find_table 정밀도 | find_table 재현율 | 답 없음 확정 |", "|---|---|---|---|---|"]
    for i in ids:
        s4 = next((r for r in rows if r["id"] == i and r["mode"] == "s4" and r["answerable"]), None)
        ft = next(r for r in rows if r["id"] == i and r["mode"] == "find_table")
        lines.append(f"| {i} | {s4['set_recall10']:.2f} | {ft['precision']:.2f} | {ft['set_recall']:.2f} | "
                     f"{'' if ft['answerable'] else ('맞음' if not ft['found'] else '틀림')} |" if s4 else
                     f"| {i} | - | - | - | {'맞음' if not ft['found'] else '틀림'} |")
    return "SQL 묶음: 본문 검색 대 find_table\n" + "\n".join(lines)


def provenance(conn) -> dict:
    srcs = conn.execute("select name, commit_sha, dirty, ingested_at from sources order by id").fetchall()
    app = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                         check=False, capture_output=True, text=True).stdout.strip()
    return {"app_commit": app, "sources": [{"name": n, "commit": c, "dirty": d, "ingested_at": str(t)} for n, c, d, t in srcs]}


def main() -> int:
    load_dotenv(ROOT / ".env")
    private = Path(os.environ["PRIVATE_DIR"])
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=str(private / "sets/retrieval.v1.jsonl"))
    ap.add_argument("--all", action="store_true", help="S0~S4-dup 모두")
    ap.add_argument("--modes", default="s1,s3")
    ap.add_argument("--scoped", action="store_true", help="설정마다 문항의 scope 로 좁힌 행(설정+scope)을 함께 잰다")
    args = ap.parse_args()
    modes = list(MODES) if args.all else args.modes.split(",")
    if args.scoped:
        modes = [m for mode in modes for m in (mode, mode + SCOPED)]
    items = load_set(Path(args.set))
    if args.scoped and not any(q.get("scope") for q in items):
        sys.exit(f"{Path(args.set).name}: scope 를 적은 문항이 없다. --scoped 는 scope 칸이 있는 평가셋(v2)에 쓴다")
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        rows = asyncio.run(run(conn, items, modes))
        meta = {"at": datetime.now().isoformat(timespec="seconds"), "set": Path(args.set).name, "modes": modes,
                **provenance(conn)}
    out = private / "results" / f"retrieval-{datetime.now():%Y%m%d-%H%M}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"meta": meta}, ensure_ascii=False) + "\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # SQL 묶음 표는 s4 행과 find_table 행을 나란히 놓는다. s4 를 재지 않았으면 빈 칸을 "틀림"으로 찍던 것을 막는다
    parts = [table(rows, modes), group_table(rows, modes)] + ([sql_table(rows)] if "s4" in modes else [])
    print(*parts, f"원본: {out}", sep="\n\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())