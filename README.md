# devdocs-agent

직접 만든 디자인 시스템, 프론트·백엔드 개발 하네스, 앱의 SQL 매퍼, 개발 원칙 문서에 대해 질문하면 출처를 붙여 답하는 개발 지식 에이전트입니다.

> **개발 중입니다.** M0~M4와 M5 앞 단계(검색 출처 범위)까지 구현했고, 모델 비교와 공개 준비가 남았습니다.
> 이 저장소에는 코드만 올립니다. 근거 자료(코퍼스), 평가셋, 측정 원본은 공개하지 않습니다.

## 하는 일

- **두 계층 검색**
  - 구조 계층: 매퍼 XML 을 파싱한 SQL 인덱스, 컴포넌트 API, 디자인 토큰. "이 테이블을 쓰는 쿼리"처럼 답이 집합인 질문에 확정 답을 주고, 없으면 없다고 답합니다.
  - 본문 계층: BM25(한국어 형태소 + 식별자 분해), bge-m3 벡터 검색(pgvector), RRF, 리랭커. "왜 이렇게 정했나"처럼 문서를 읽어야 하는 질문을 맡습니다. 출처 범위(`sources`)를 주면 그 안에서만 찾습니다.
- **사본 접기**: 여러 저장소에 복사된 같은 문서를 내용 해시로 대표 문서 하나에 묶습니다.
- **LLM 직접 호출**: OpenAI 호환 API 로 로컬 모델(Ollama)과 클라우드 모델을 프로필만 바꿔 교체합니다. 외부 프로필에서는 외부 전송이 막힌 청크를 근거에서 뺍니다.
- **스트리밍 API**: FastAPI SSE 로 검색 결과, 생각 토큰, 답변 토큰, 도구 호출, 사용량을 차례로 보냅니다. 요청마다 첫 토큰 시간(TTFT), 초당 토큰, 비용을 기록합니다.
- **도구와 승인**: MCP 서버(`devdocs-tools`)가 조회 도구 6개와 쓰기 도구 1개를 제공합니다. 쓰기 도구는 도구 주석과 정책 파일 두 겹으로 멈추고, 승인 API 가 발급한 1회용 토큰이 있어야 실행됩니다.
- **평가**: 검색(Recall@k, MRR, nDCG), 답변(필수 사실 채점, 인용·거절 정확도), 채점기와 사람 채점의 일치율을 잽니다.

## 진행 상황

| 단계 | 내용 | 상태 |
|---|---|---|
| M0 | 환경 준비, 모델별 스트리밍·도구 호출 smoke 시험 | 완료 |
| M1 | LLM 클라이언트, `/v1/chat` SSE, 요청 지표 | 완료 |
| M2 | 적재, 사본 접기, 두 계층 검색, 검색 평가 | 완료 |
| M3 | RAG 답변(인용과 거절), 답변 평가, 채점기 | 완료 |
| M4 | MCP 도구 서버, 에이전트 루프, 사람 승인 | 흐름 완료(답변 품질은 아래 '알려진 문제') |
| M5 앞 | 검색 출처 범위 | 완료 |
| M5 | 도구·성능 평가, 모델 비교, Langfuse | 남음 |
| M6 | 공개 샘플 코퍼스, 공개 전 점검 | 남음 |

## 지금까지 잰 값

평가셋 40문항(답이 있는 37문항) 기준이고, 모두 한 번 잰 값입니다.

| 항목 | 값 |
|---|---|
| 검색 Recall@10: BM25 기준선 → 형태소·식별자 분해 BM25 | 0.16 → 0.24 |
| 검색 Recall@10: 벡터 검색, 모든 출처 → 출처 범위 안 | 0.49 → 0.62 |
| RRF / 리랭커 Recall@10 | 0.43 / 0.43 (리랭커는 지연 약 6초, 기본 경로에서 뺌) |
| SQL 구조 질문 재현율: 본문 검색 평균 → `find_table` | 0.25 → 8문항 중 7문항 1.00 |
| RAG 답변 정답률 (`qwen3.6:35b`, 벡터 검색 상위 10) | 0.08 |
| LLM 채점기와 사람 채점 일치 | 14/15 |

## 알려진 문제

- **답변 정답률이 낮습니다.** 근거에 정답 청크가 든 문항이 절반 정도이고, 필수 사실 목록 대부분을 아직 사람이 대조하지 않았습니다. 출처 범위 검색 조건으로 다시 잴 예정입니다.
- **agent 모드가 '없다'는 확정 결과를 받으면 결론을 잘 내지 못합니다.** 같은 질문 10번 중 6번은 답 없이 끝났고(생각 토큰 잘림, 호출 상한), 답한 4번은 비슷한 다른 테이블로 바꿔 답했습니다. 실패하면 도구가 돌려준 원래 결과를 `evidence` 로 함께 보냅니다.
- 벡터 색인(HNSW)은 만들어 두었지만 지금 규모(청크 2,816개)에서는 계획기가 전체 스캔을 고릅니다. 순위는 정확한 값입니다.

## 실행

준비물: Python 3.13, [uv](https://docs.astral.sh/uv/), Docker, Ollama(사용할 모델과 `bge-m3`).

```bash
cp .env.example .env    # API_KEY, DATABASE_URL, PRIVATE_DIR 를 채운다. API_KEY 가 비어 있으면 /v1/chat 은 401 이다
docker compose up -d
docker compose exec -T devdocs-pg psql -U devdocs -d devdocs -v ON_ERROR_STOP=1 < src/devdocs_agent/db/schema.sql

cp config/corpus.example.yaml "$PRIVATE_DIR/corpus.yaml"   # 적재할 출처 경로를 적는다
uv run python scripts/ingest.py    # 검사, 사본 접기, 청크와 SQL 인덱스 적재
uv run python scripts/embed.py     # 벡터가 없는 청크 임베딩

uv run uvicorn devdocs_agent.api.main:app --port 8000
```

```bash
# RAG: 근거를 찾아 한 번에 답한다. sources 를 주면 그 출처 안에서만 찾는다
curl -N -X POST localhost:8000/v1/chat -H "X-API-Key: $API_KEY" -H 'Content-Type: application/json' \
  -d '{"message":"Select 목록이 카드 밖으로 잘리지 않게 하려면?","mode":"rag","sources":["design-system"]}'
# event: meta → retrieval → reasoning … → token … → usage → done

# agent: 모델이 MCP 도구를 골라 쓴다. 쓰기 도구 앞에서는 approval_required 로 멈춘다
curl -N -X POST localhost:8000/v1/chat -H "X-API-Key: $API_KEY" -H 'Content-Type: application/json' \
  -d '{"message":"이 테이블을 UPDATE 하는 쿼리는?","mode":"agent"}'
curl -X POST localhost:8000/v1/approvals/<id> -H "X-API-Key: $API_KEY" -H 'Content-Type: application/json' \
  -d '{"decision":"approve"}'
```

MCP 서버만 따로 띄우려면(예: Claude Code 에 등록):

```bash
uv run python -m devdocs_agent.mcp_server.server
```

테스트는 가짜 LLM 으로 돌아서 Ollama 와 DB 가 없어도 됩니다.

```bash
uv run pytest -m "not live"
```

`scripts/smoke.py` 는 M0 에서 모델마다 스트리밍과 도구 호출이 되는지 점검한 도구입니다. 그래서 "LLM 호출은 `llm/client.py` 에서만" 규칙의 예외로, OpenAI SDK 를 직접 부릅니다.

## 기술

Python 3.13 · FastAPI · openai SDK · PostgreSQL 18 + pgvector · psycopg 3 · kiwipiepy · bm25s · sentence-transformers · Ollama · MCP · Docker
