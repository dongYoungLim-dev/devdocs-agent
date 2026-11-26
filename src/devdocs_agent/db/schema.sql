-- M1 에서는 requests 만 만든다. 나머지 테이블은 쓰는 마일스톤에서 추가한다(설계서 2-8)
create extension if not exists vector;

create table if not exists requests (
                                        id                uuid primary key,          -- SSE 이벤트의 request_id 와 같은 값
                                        created_at        timestamptz default now(),
                                        profile           text,
                                        model             text,
                                        mode              text,
                                        step              int,                       -- 에이전트 루프 단계(M4). M1 은 1
                                        prompt_tokens     int,
                                        completion_tokens int,
                                        reasoning_tokens  int,                       -- 추정값일 수 있다(metrics.py 참고)
                                        ttft_ms           int,                       -- 첫 델타(생각 포함)
                                        ttft_content_ms   int,                       -- 첫 답변 토큰
                                        total_ms          int,
                                        tps               real,                      -- 생성 구간 초당 출력 토큰
                                        cost_usd          numeric(10,6),
                                        finish_reason     text,                      -- stop | length | tool_calls. length 면 max_tokens 에 잘린 것
                                        status            text check (status in ('ok', 'error', 'cancelled')),
                                        error             text                       -- 실패 시 {"type", "status", "body"} JSON
);

-- M2: 적재와 두 계층 검색. 설계서 2-8 에 v0.3 외부 전송 표시(egress)와 평가용 안정 키(chunk_key)를 더했다
create table if not exists sources (
                                       id          serial primary key,
                                       name        text unique not null,          -- corpus.yaml 의 name
                                       kind        text not null,                 -- ds | harness | structure-note | app
                                       root        text not null,                 -- 로컬 경로. 이 테이블은 저장소 밖 DB 에만 있다
                                       egress      text not null check (egress in ('allow', 'conditional', 'deny')),
                                       commit_sha  text,                          -- git 이 아니면 null
                                       dirty       boolean,                       -- 적재 때 커밋하지 않은 변경이 있었나
                                       ingested_at timestamptz default now()
);

create table if not exists documents (
                                         id           bigserial primary key,
                                         source_id    int not null references sources(id) on delete cascade,
                                         path         text not null,                -- 출처 루트 기준 상대 경로(NFC)
                                         doc_type     text not null,                -- md | component | hook | mapper | migration | java | json | code
                                         body         text not null,                -- 연락처를 가린 뒤의 본문
                                         sha256       text not null,                -- 가리기 전 원본 파일의 해시(재현 확인용)
                                         canonical_id bigint references documents(id) on delete set null,  -- 같은 내용 사본이면 대표 문서
                                         egress       boolean not null default false,
                                         unique (source_id, path)
);

create table if not exists chunks (
                                      id            bigserial primary key,
                                      doc_id        bigint not null references documents(id) on delete cascade,
                                      chunk_key     text unique not null,        -- 다시 적재해도 같은 값. 평가셋 gold 는 이 키로 적는다
                                      canonical_key text not null,               -- 사본 청크면 대표 문서 청크의 키, 아니면 자기 키
                                      ord           int not null,
                                      header        text not null,               -- [출처 경로 > 절]
                                      text          text not null,
                                      est_tokens    int,
                                      egress        boolean not null default false,
                                      embedding     vector(1024)
);

create table if not exists sql_statements (
                                              id           bigserial primary key,
                                              doc_id       bigint not null references documents(id) on delete cascade,
                                              project      text not null,                -- 출처 이름
                                              namespace    text,
                                              statement_id text,
                                              kind         text,                         -- select | insert | update | delete
                                              sql_text     text not null,
                                              chunk_key    text                          -- 이 문장의 청크(평가에서 find_table 결과를 청크와 맞춘다)
);

create table if not exists sql_table_refs (
                                              statement_id bigint not null references sql_statements(id) on delete cascade,
                                              table_name   text not null,
                                              access       text not null check (access in ('read', 'write'))
);
create index if not exists sql_table_refs_table on sql_table_refs (table_name);

create table if not exists components (
                                          id        serial primary key,
                                          name      text unique not null,
                                          file_path text not null,
                                          summary   text,                            -- 컴포넌트 함수 위 JSDoc 첫 문단
                                          props     jsonb not null,                  -- [{name, type, optional, default, doc}]
                                          doc_id    bigint references documents(id) on delete cascade
);

create table if not exists tokens (
                                      name   text not null,                      -- font.size.md 처럼 점으로 이은 경로
                                      theme  text not null,                      -- 파일 이름에서 뽑은 테마(core, primitive, theme-warm.dark …)
                                      value  text not null,
                                      type   text,
                                      doc    text,
                                      doc_id bigint references documents(id) on delete cascade,
                                      primary key (name, theme)
);


-- M3: 외부 프로필이 외부 전송 불가 청크를 근거에서 뺀 개수(설계서 v0.3). RAG 가 아닌 호출은 null
alter table requests add column if not exists egress_dropped int;



-- M4: 에이전트 실행, 승인, 이슈 보관함(설계서 2-6, 2-8). 실행 상태를 DB 에 두어 승인 뒤 다른 요청에서 이어 간다
create table if not exists agent_runs (
                                          id         uuid primary key,          -- SSE 의 request_id 와 같은 값
                                          profile    text not null,
                                          model      text not null,
                                          state      text not null check (state in ('running', 'waiting', 'done', 'error')),
                                          step       int not null default 0,    -- 지금까지 부른 LLM 호출 수
                                          messages   jsonb not null,            -- 모델에 보낸 대화 전체(도구 결과 포함)
                                          pending    jsonb not null default '[]', -- 승인을 기다리느라 아직 실행하지 않은 도구 호출
                                          updated_at timestamptz default now()
);

create table if not exists approvals (
                                         id         uuid primary key,
                                         run_id     uuid not null references agent_runs(id) on delete cascade,
                                         tool       text not null,
                                         args       jsonb not null,            -- 모델이 고른 인자. 서버는 같은 인자일 때만 토큰을 받는다
                                         status     text not null check (status in ('pending', 'approved', 'rejected', 'executed')),
                                         token      text unique,               -- 승인할 때 만드는 1회용 값. 서버가 쓰면 executed 로 바뀐다
                                         note       text,
                                         created_at timestamptz default now(),
                                         decided_at timestamptz
);

create table if not exists issue_outbox (
                                            id          serial primary key,
                                            repo        text not null,
                                            title       text not null,
                                            body        text not null,
                                            approval_id uuid references approvals(id),
                                            created_at  timestamptz default now(),
                                            github_url  text                     -- dry-run 이면 null
);

-- M4: 에이전트 실행 하나가 LLM 을 여러 번 부른다. 어느 실행의 몇 번째 호출인지 남긴다(step 칸은 M1 부터 있다)
alter table requests add column if not exists run_id uuid;