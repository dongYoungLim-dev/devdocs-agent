"""평가셋 gold 확인. 모든 gold chunk_key 가 지금 DB 에 있는지 먼저 본다(설계서 4-1). 없으면 평가를 시작하지 않는다.

실행:
  uv run python eval/check_gold.py                       # $PRIVATE_DIR/sets/retrieval.v1.jsonl 확인
  uv run python eval/check_gold.py --sql-gold career --access write --project career-folio
                                                         # SQL 문항의 gold 후보(find_table 결과의 청크 키)를 출력
"""

import argparse
import json
import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv

from devdocs_agent.structure.sql_index import find_table

ROOT = Path(__file__).resolve().parent.parent


def load_set(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=str(Path(os.environ["PRIVATE_DIR"]) / "sets/retrieval.v1.jsonl"))
    ap.add_argument("--sql-gold")
    ap.add_argument("--access", choices=["read", "write"])
    ap.add_argument("--project")
    args = ap.parse_args()
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        if args.sql_gold:  # gold 는 기계로 뽑고 사람이 확인한다(설계서 4-1)
            r = find_table(conn, args.sql_gold, args.project, args.access)
            print(json.dumps([s["chunk_key"] for s in r["statements"]], ensure_ascii=False))
            return 0
        canon = dict(conn.execute("select chunk_key, canonical_key from chunks").fetchall())
        names = {r[0] for r in conn.execute("select name from sources").fetchall()}
    items = load_set(Path(args.set))
    problems, notes = [], []
    for q in items:
        for key in q["gold"]:
            if key not in canon:
                problems.append(f"{q['id']}: 없는 키 {key}")
            elif canon[key] != key:
                problems.append(f"{q['id']}: 사본 청크 키 {key} → 대표 {canon[key]} 로 적는다")
        for name in q.get("scope", []):  # v2 부터 있는 칸. 적재된 출처 이름이어야 한다
            if name not in names:
                problems.append(f"{q['id']}: scope 에 없는 출처 {name}")
        if q.get("answerable", True) and not q["gold"]:
            problems.append(f"{q['id']}: 답이 있는 문항인데 gold 가 비어 있다")
        if q["group"] == "sql" and not q.get("table"):  # 실패로 치지 않는다. run_retrieval 이 find_table 비교에서 뺀다
            notes.append(f"{q['id']}: SQL 문항인데 table 이 없다. find_table 비교에서 빠진다")
    groups = {}
    for q in items:
        groups[q["group"]] = groups.get(q["group"], 0) + 1
    print(f"문항 {len(items)}개 {groups}, 사본 구분 태그 {sum('copy' in q.get('tags', []) for q in items)}개, "
          f"scope 를 적은 문항 {sum(bool(q.get('scope')) for q in items)}개")
    for p in problems:
        print("  -", p)
    for n in notes:
        print("  참고:", n)
    print("통과" if not problems else f"문제 {len(problems)}건")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())