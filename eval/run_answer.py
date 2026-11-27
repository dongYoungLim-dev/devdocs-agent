"""답변 평가(설계서 4-2, 12-3 M3): 문항마다 검색 → 답변 → 채점. 정답률, 인용 정확도, 거절 정확도를 낸다.

실행: uv run python eval/run_answer.py --model qwen3.6:35b
      uv run python eval/run_answer.py --model qwen3.6:35b --ids ds-03,none-01   # 일부 문항만
결과: 표는 화면, 문항별 원본은 $PRIVATE_DIR/results/answer-YYYYMMDD-HHMM.jsonl (커밋하지 않는다)

답변을 모두 만든 뒤에 채점한다. 답변 모델과 채점 모델을 번갈아 올리면 Ollama 가 모델을 계속 바꿔 올려 느려진다.
"""

import argparse
import asyncio
import hashlib
import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

import psycopg
from dotenv import load_dotenv

from devdocs_agent.agent import context, prompts
from devdocs_agent.llm import client, profiles
from devdocs_agent.rag.search import Searcher

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics  # eval/ 는 패키지가 아니라서 같은 폴더의 모듈을 경로를 더해 가져온다
from check_gold import load_set
from judge import judge
from run_retrieval import provenance

ROOT = Path(__file__).resolve().parent.parent


async def answer_one(searcher, target, q: dict, scoped: bool = False) -> dict:
    hits, dropped = await context.retrieve(searcher, q["question"], target, q.get("scope") if scoped else None)
    text, usage = "", {}
    async for ev in client.stream_chat(target, prompts.build_messages(q["question"], hits),
                                       request_id=uuid.uuid4(), mode="eval_answer", egress_dropped=dropped):
        if isinstance(ev, client.Token):
            text += ev.delta
        elif isinstance(ev, client.Done):
            usage = ev.usage
    cited = [hits[n - 1].canonical_key for n in prompts.cited_numbers(text) if 0 < n <= len(hits)]
    return {"answer": text, "refused": prompts.is_refusal(text), "context": [h.canonical_key for h in hits],
            "cited": cited, "egress_dropped": dropped, "usage": usage}


async def run(conn, items: list[dict], target, judge_target, scoped: bool = False) -> list[dict]:
    searcher = Searcher(conn, profiles.resolve_embed(target.profile))
    rows = []
    for q in items:
        gold = set(q["gold"])
        row = {"id": q["id"], "group": q["group"], "tags": q.get("tags", []), "answerable": q["answerable"]}
        # 외부 프로필은 외부 전송 불가 청크가 정답인 문항을 건너뛴다(설계서 v0.3). 근거를 줄 수 없으니 재는 의미가 없다
        if target.allow_egress and any(not searcher.meta[k][4] for k in gold):
            rows.append(row | {"skipped": "egress"})
            continue
        row |= await answer_one(searcher, target, q, scoped)
        row["gold_in_context"] = sum(k in gold for k in row["context"])
        row["cited_gold"] = sum(k in gold for k in row["cited"])
        rows.append(row)
        print(f"  {q['id']} 답변 {row['usage'].get('total_ms')}ms", file=sys.stderr)
    for row, q in zip(rows, items, strict=True):
        if row.get("skipped"):
            continue
        if not row["answerable"]:
            row["correct"] = row["refused"]  # 답 없음 문항은 거절해야 정답이다
        elif row["refused"]:
            row["correct"] = False  # 답이 있는데 거절했다
        else:
            row["judge"] = await judge(judge_target, q["question"], q["facts"], row["answer"])
            row["correct"] = row["judge"]["correct"]  # None 이면 채점 실패
        print(f"  {q['id']} 채점 {row['correct']}", file=sys.stderr)
    return rows


def ratio(n: int, d: int) -> str:
    return f"{n / d:.2f} ({n}/{d})" if d else "-"


def table(rows: list[dict]) -> str:
    done = [r for r in rows if not r.get("skipped")]
    ans = [r for r in done if r["answerable"]]
    none = [r for r in done if not r["answerable"]]
    graded = [r for r in ans if r["correct"] is not None]
    cited = sum(len(r["cited"]) for r in ans)
    ttft = [r["usage"]["ttft_content_ms"] for r in done if r["usage"].get("ttft_content_ms") is not None]
    lines = [
        "| 항목 | 값 |", "|---|---|",
        f"| 정답률 (답 있는 문항, 채점 실패 제외) | {ratio(sum(r['correct'] for r in graded), len(graded))} |",
        f"| 채점 실패 | {len(ans) - len(graded)} |",
        f"| 인용 정확도 (인용한 청크 중 gold) | {ratio(sum(r['cited_gold'] for r in ans), cited)} |",
        f"| 거절 정확도 (답 없음 문항 중 거절) | {ratio(sum(r['refused'] for r in none), len(none))} |",
        f"| 잘못 거절 (답 있는 문항 중 거절) | {ratio(sum(r['refused'] for r in ans), len(ans))} |",
        f"| 근거에 gold 가 1개 이상 든 문항 | {ratio(sum(r['gold_in_context'] > 0 for r in ans), len(ans))} |",
        f"| 첫 답변 토큰 p50 / p95 | {metrics.percentile(ttft, 50):.0f}ms / {metrics.percentile(ttft, 95):.0f}ms |",
        f"| 건너뜀 (외부 전송 불가 gold) | {len(rows) - len(done)} |",
    ]
    return "\n".join(lines)


def group_table(rows: list[dict]) -> str:
    done = [r for r in rows if not r.get("skipped") and r["answerable"]]
    groups = sorted({r["group"] for r in done})
    cells = [f"{sum(bool(r['correct']) for r in done if r['group'] == g)}/{sum(r['group'] == g for r in done)}"
             for g in groups]
    return "묶음별 정답(정답/문항)\n| " + " | ".join(groups) + " |\n" + "|---" * len(groups) + "|\n| " + " | ".join(cells) + " |"


def main() -> int:
    load_dotenv(ROOT / ".env")
    private = Path(os.environ["PRIVATE_DIR"])
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--profile")
    ap.add_argument("--judge", default="gpt-oss:20b", help="채점 모델(로컬). 답변 모델과 달라야 한다")
    ap.add_argument("--set", default=str(private / "sets/answer.v1.jsonl"))
    ap.add_argument("--retrieval-set", default=str(private / "sets/retrieval.v1.jsonl"))
    ap.add_argument("--ids", help="쉼표로 나눈 문항 id. 없으면 answer 셋 전체")
    ap.add_argument("--scoped", action="store_true", help="문항의 scope(출처 목록) 안에서만 검색한다. scope 칸이 있는 검색 평가셋(v2)과 같이 쓴다")
    args = ap.parse_args()
    if args.model == args.judge:
        sys.exit("답변 모델과 채점 모델이 같다. 자기 답을 자기가 채점하면 점수가 부풀 수 있다(설계서 10장 위험 12)")
    target = profiles.resolve(args.profile, args.model)
    judge_target = profiles.resolve("onprem", args.judge)  # 채점은 언제나 로컬에서 한다(외부 전송 없음)
    questions = {q["id"]: q for q in load_set(Path(args.retrieval_set))}
    items = []
    for a in load_set(Path(args.set)):
        q = questions[a["id"]] | a
        q["answerable"] = q.get("answerable", True)
        if q["answerable"] and not 2 <= len(q["facts"]) <= 4:
            sys.exit(f"{q['id']}: 답 있는 문항은 필수 사실이 2~4개여야 한다(지금 {len(q['facts'])}개)")
        items.append(q)
    if args.ids:
        wanted = args.ids.split(",")
        items = [q for q in items if q["id"] in wanted]
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        rows = asyncio.run(run(conn, items, target, judge_target, args.scoped))
        meta = {"at": datetime.now().isoformat(timespec="seconds"), "set": Path(args.set).name,
                "model": target.model, "profile": target.profile, "judge": judge_target.model,
                "search": context.SEARCH_MODE, "scoped": args.scoped, "k": context.K, "max_tokens": target.spec.get("max_tokens"),
                "prompt_sha": hashlib.sha256(prompts.SYSTEM.encode()).hexdigest()[:12], **provenance(conn)}
    out = private / "results" / f"answer-{datetime.now():%Y%m%d-%H%M}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"meta": meta}, ensure_ascii=False) + "\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{target.model} (채점 {judge_target.model}, 검색 {context.SEARCH_MODE})", table(rows), group_table(rows),
          f"원본: {out}", sep="\n\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())