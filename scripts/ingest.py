"""M2 적재: corpus.yaml 의 출처를 검사하고, 사본을 접고, 청크와 SQL 구조 인덱스를 DB 에 넣는다.

실행: uv run python scripts/ingest.py
보고서: $PRIVATE_DIR/ingest_report.json (저장소 밖, 커밋하지 않는다)
"""

import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import psycopg
from dotenv import load_dotenv

from devdocs_agent.ingest import (
    chunk_code,
    chunk_md,
    collect,
    components,
    dedup,
    guard,
    mapper_parser,
    store,
    tokens,
)
from devdocs_agent.ingest.text import est_tokens, make_key

ROOT = Path(__file__).resolve().parent.parent

DOC_TYPE = {".md": "md", ".xml": "mapper", ".sql": "migration", ".java": "java", ".json": "json"}


def doc_type_of(kind: str, path: str) -> str:
    suffix = Path(path).suffix
    if suffix in DOC_TYPE:
        return DOC_TYPE[suffix]
    if suffix in {".tsx", ".ts"} and kind == "ds" and path.startswith("packages/ui/"):
        return "component"
    if suffix in {".mjs", ".js"}:
        return "hook"
    return "code"


def main() -> int:
    load_dotenv(ROOT / ".env")
    private = Path(os.environ["PRIVATE_DIR"])
    rules = guard.load_rules(private / "pii_patterns.yaml")
    sources, files = collect.collect(private / "corpus.yaml")
    print(f"수집: 출처 {len(sources)}, 파일 {len(files)}", file=sys.stderr)

    report = {"at": datetime.now().isoformat(timespec="seconds"), "sources": {}, "skipped": [], "masked": Counter(),
              "mapper_errors": []}
    per = defaultdict(Counter)
    kept = []  # (SourceFile, 검사 결과)
    for f in files:
        v = guard.check(f.text, rules)
        if v.skip_reason:
            report["skipped"].append({"source": f.source.name, "path": f.path, "reason": v.skip_reason})
            per[f.source.name]["skipped"] += 1
            continue
        report["masked"].update(v.masked)
        kept.append((f, v))

    canon = dedup.canonical_map([f.sha256 for f, _ in kept])

    # 매퍼는 다른 파일의 <sql> 조각을 include 할 수 있어, 문장을 만들기 전에 조각부터 모두 모은다
    fragments, parsed = {}, {}
    for i, (f, v) in enumerate(kept):
        if doc_type_of(f.source.kind, f.path) == "mapper" and canon[i] == i:
            try:
                ns, root = mapper_parser.parse_namespace(v.text)
                parsed[i] = (ns, root)
                fragments.update(mapper_parser.fragments_of(ns, root))
            except Exception as e:  # noqa: BLE001 - 파싱 실패도 보고서에 남기고 다음 파일로 간다
                report["mapper_errors"].append({"source": f.source.name, "path": f.path, "error": type(e).__name__})

    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        store.reset(conn)
        source_ids = {s.name: store.insert_source(conn, s) for s in sources}
        doc_ids, chunk_keys = {}, {}  # 문서 번호, 대표 문서의 청크 키 목록
        for i, (f, v) in enumerate(kept):
            src, dtype = f.source, doc_type_of(f.source.kind, f.path)
            doc_egress = src.egress != "deny" and v.no_egress_reason is None
            doc_ids[i] = store.insert_document(conn, source_ids[src.name], f.path, dtype, v.text, f.sha256, doc_egress)
            per[src.name]["documents"] += 1
            if not doc_egress:
                per[src.name]["documents_no_egress"] += 1

            if dtype == "mapper":
                if i not in parsed and canon[i] == i:
                    chunk_keys[i] = []
                    continue  # 파싱 실패. 보고서 mapper_errors 에 남았다
                ns, root = parsed.get(canon[i], (None, None))
                statements = mapper_parser.statements_of(ns, root, fragments) if root is not None else []
                pieces = [(f"{st.statement_id} ({st.kind})", st.sql) for st in statements]
            elif dtype == "md":
                pieces = chunk_md.chunk_md(v.text)
            else:
                pieces = chunk_code.chunk_code(v.text, dtype)

            seen: dict[str, int] = {}
            rows, keys = [], []
            for ord_, (section, body) in enumerate(pieces):
                key = make_key(src.name, f.path, section, seen)
                header = f"[{src.name} {f.path} > {section}]"
                # 사본이면 대표 문서의 같은 순번 청크를 가리킨다(평가에서 사본 적중을 대표 청크로 셈한다)
                ckey = chunk_keys[canon[i]][ord_] if canon[i] != i else key
                egress = doc_egress and not (src.egress == "conditional" and dtype == "migration"
                                             and guard.has_data_insert(body))
                rows.append((doc_ids[i], key, ckey, ord_, header, body, est_tokens(body), egress))
                keys.append(key)
                per[src.name]["chunks"] += 1
                per[src.name]["chunks_no_egress"] += not egress
            store.insert_chunks(conn, rows)
            chunk_keys[i] = keys

            if canon[i] != i:
                store.set_canonical(conn, doc_ids[i], doc_ids[canon[i]])
                per[src.name]["folded"] += 1
            elif dtype == "mapper":
                for st, key in zip(statements, keys, strict=True):
                    store.insert_statement(conn, doc_ids[i], src.name, st, key)
                    per[src.name]["sql_statements"] += 1
            elif dtype == "component" and (comp := components.parse_component(v.text)):
                store.insert_component(conn, doc_ids[i], f.path, comp)
                per[src.name]["components"] += 1
            elif dtype == "json" and f.path.endswith(".tokens.json"):
                token_rows = tokens.flatten(json.loads(v.text))
                store.insert_tokens(conn, doc_ids[i], tokens.theme_of(f.path), token_rows)
                per[src.name]["tokens"] += len(token_rows)

    for s in sources:
        report["sources"][s.name] = {"kind": s.kind, "egress": s.egress, "commit": s.commit_sha, "dirty": s.dirty,
                                     **per[s.name]}
    (private / "ingest_report.json").write_text(store.dumps(report), encoding="utf-8")
    print(store.dumps({k: v for k, v in report["sources"].items()}))
    print(f"건너뜀 {len(report['skipped'])}, 가림 {dict(report['masked'])}, 매퍼 파싱 실패 {len(report['mapper_errors'])}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())