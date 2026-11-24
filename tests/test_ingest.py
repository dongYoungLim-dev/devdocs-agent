"""적재 단위 테스트(설계서 8장). 예시는 모두 가상 값이다."""

from pathlib import Path

import pytest
import yaml

from devdocs_agent.ingest import chunk_code, chunk_md, dedup, guard, mapper_parser
from devdocs_agent.ingest.text import est_tokens, make_key, nfc

RULES = {
    "skip": {"rrn": r"\b\d{6}-[1-4]\d{6}\b"},
    "mask": {"email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "phone": r"01[016789]-?\d{3,4}-?\d{4}"},
    "mask_allow": r".*@(?:example\.com|github\.com)|01[016789]-?(?:1234|0000)-?\d{4}",
    "no_egress": {"company": "가상상사"},
}


@pytest.fixture
def rules(tmp_path: Path) -> guard.Rules:
    (tmp_path / "rules.yaml").write_text(yaml.safe_dump(RULES, allow_unicode=True), encoding="utf-8")
    return guard.load_rules(tmp_path / "rules.yaml")


def test_secret_file_is_skipped(rules):
    # gitleaks 의 generic-api-key 규칙에 걸리는 가짜 키
    text = 'api_key = "Zx8Kq2Lm9Pw4Rt6Vy1Bn3Cd5Fg7Hj0Ks"\n' # gitleaks:allow
    assert guard.check(text, rules).skip_reason == "secret"


def test_rrn_file_is_skipped(rules):
    assert guard.check("주민번호 900101-1234567", rules).skip_reason == "rrn"


def test_contacts_are_masked_but_examples_kept(rules):
    v = guard.check("담당 김가상 hong.gildong@mail.co.kr 010-3842-1975, 예시 user@example.com 010-1234-5678", rules)
    assert v.skip_reason is None
    assert "[email]" in v.text and "[phone]" in v.text
    assert "user@example.com" in v.text and "010-1234-5678" in v.text
    assert v.masked == {"email": 1, "phone": 1}


def test_company_pattern_blocks_egress(rules):
    assert guard.check("가상상사 요청으로 만든 화면", rules).no_egress_reason == "company"


def test_data_insert_only_in_migrations():
    assert guard.has_data_insert("INSERT INTO leave_type (code, name) VALUES ('AL', '연차');")
    assert not guard.has_data_insert("INSERT INTO leave_type (code, name) VALUES (#{code}, #{name})")


def test_dedup_points_to_first():
    assert dedup.canonical_map(["a", "b", "a", "c", "b"]) == [0, 1, 0, 3, 1]


def test_nfc_and_key():
    assert nfc("한글.md") == "한글.md"
    assert nfc("한.md") == "한.md"  # NFD 자모 → NFC 한 글자
    seen: dict[str, int] = {}
    assert make_key("ds", "a.md", "예", seen) == "ds:a.md#예"
    assert make_key("ds", "a.md", "예", seen) == "ds:a.md#예~1"


def test_md_chunks_by_heading_and_skips_code_comments():
    text = "# 제목\n머리\n## 가\n내용 가\n```bash\n# 주석은 제목이 아니다\n```\n### 가-1\n내용\n## 나\n내용 나\n"
    sections = [s for s, _ in chunk_md.chunk_md(text)]
    assert sections == ["제목", "가", "가 > 가-1", "나"]


def test_long_md_is_split_under_limit():
    body = "## 긴 절\n" + "\n\n".join("문단 " + "가" * 300 for _ in range(8))
    parts = chunk_md.chunk_md(body)
    assert len(parts) > 1 and all(est_tokens(b) <= chunk_md.MAX_TOKENS for _, b in parts)
    assert parts[0][0].startswith("긴 절 (1/")


def test_hook_split_by_function():
    fn = "function {n}() {{\n" + "  const x = '" + "a" * 1500 + "'\n}}\n"
    text = "const A = 1\n" + fn.format(n="first") + fn.format(n="second")
    # 함수 하나가 약 380토큰이라 (상단)+first 가 700 안에서 합쳐지고, second 는 따로 남는다
    assert [s for s, _ in chunk_code.chunk_code(text, "hook")] == ["(상단)", "second"]


MAPPER_A = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE mapper PUBLIC "-//mybatis.org//DTD Mapper 3.0//EN" "https://mybatis.org/dtd/mybatis-3-mapper.dtd">
<mapper namespace="demo.OrderMapper">
  <sql id="cols">o.id, o.amount</sql>
  <select id="list">
    SELECT <include refid="cols"/>, c.name
      FROM demo_order o JOIN demo_customer c ON c.id = o.customer_id
    <where>
      <if test="status != null">o.status = #{status}</if>
      AND o.id IN (SELECT order_id FROM demo_order_item WHERE qty &gt; 0)
    </where>
  </select>
  <insert id="save">INSERT IGNORE INTO demo_order (id, amount) VALUES (#{id}, #{amount})
    ON DUPLICATE KEY UPDATE amount = VALUES(amount)</insert>
  <update id="touch">UPDATE demo_order SET updated_at = NOW() WHERE id = #{id}</update>
  <delete id="purge">DELETE FROM demo_order_item WHERE order_id = #{id}</delete>
  <select id="lock">SELECT id FROM demo_order WHERE id = #{id} FOR UPDATE</select>
</mapper>"""

MAPPER_B = """<mapper namespace="demo.ReportMapper">
  <select id="orders">SELECT <include refid="demo.OrderMapper.cols"/> FROM demo_order o, demo_region r</select>
</mapper>"""


def parse_all():
    fragments, parsed = {}, []
    for xml in (MAPPER_A, MAPPER_B):
        ns, root = mapper_parser.parse_namespace(xml)
        fragments.update(mapper_parser.fragments_of(ns, root))
        parsed.append((ns, root))
    return {st.statement_id: st for ns, root in parsed for st in mapper_parser.statements_of(ns, root, fragments)}


def test_mapper_include_dynamic_tags_and_tables():
    st = parse_all()
    assert "o.id, o.amount" in st["list"].sql and "<" not in st["list"].sql
    assert st["list"].tables == {"demo_order": "read", "demo_customer": "read", "demo_order_item": "read"}
    assert st["save"].tables == {"demo_order": "write"}  # INSERT IGNORE, ON DUPLICATE KEY UPDATE 의 컬럼은 테이블 아님
    assert st["touch"].tables == {"demo_order": "write"}
    assert st["purge"].tables == {"demo_order_item": "write"}
    assert st["lock"].tables == {"demo_order": "read"}  # FOR UPDATE 는 쓰기가 아니다


def test_cross_file_include_and_comma_from():
    st = parse_all()
    assert "o.id, o.amount" in st["orders"].sql  # 다른 파일의 조각(자식 요소 없는 Element)도 찾는다
    assert st["orders"].tables == {"demo_order": "read", "demo_region": "read"}