"""검색 단위 테스트(설계서 8장): 토큰화, BM25, RRF, 컴포넌트 props, 토큰 펼치기. 예시는 모두 가상 값이다."""

from devdocs_agent.ingest.components import parse_component
from devdocs_agent.ingest.tokens import flatten, theme_of
from devdocs_agent.rag.bm25 import BM25Index
from devdocs_agent.rag.fuse import rrf
from devdocs_agent.rag.search import keep_sources
from devdocs_agent.rag.tokenize import split_ident, tokenize, tokenize_plain


def test_split_ident():
    assert split_ident("updateLeaveBalance") == ["updateleavebalance", "update", "leave", "balance"]
    assert split_ident("leave_balance") == ["leave_balance", "leave", "balance"]
    assert split_ident("HTTPServer") == ["httpserver", "http", "server"]
    assert split_ident("id") == ["id"]


def test_tokenize_drops_particles_and_keeps_identifiers():
    tokens = tokenize("주문 테이블을 수정하는 updateOrder 쿼리")
    assert {"주문", "테이블", "수정", "쿼리", "update", "order"} <= set(tokens)
    assert "을" not in tokens and "는" not in tokens
    assert tokenize_plain("주문 테이블을") == ["주문", "테이블을"]


def test_bm25_finds_by_split_identifier():
    idx = BM25Index(["a", "b"], [tokenize("updateOrderAmount 는 금액을 고친다"), tokenize("버튼 크기 기본값")])
    assert idx.search(tokenize("order amount 수정"), 2)[0][0] == "a"
    assert idx.search([], 2) == []


def test_rrf_uses_ranks_only():
    fused = dict(rrf(["a", "b", "c"], ["b", "c", "d"]))
    assert abs(fused["b"] - (1 / 62 + 1 / 61)) < 1e-12  # b: 1번 목록 2위, 2번 목록 1위
    assert max(fused, key=fused.get) == "b"
    assert set(fused) == {"a", "b", "c", "d"}


def test_keep_sources_filters_then_cuts():
    """출처로 좁힐 때는 먼저 거르고 그 안에서 k 개를 자른다. 먼저 자르면 좁힌 출처의 청크가 k 개보다 적게 남는다."""
    ranked = [("a:1", 0.9), ("b:1", 0.8), ("a:2", 0.7), ("b:2", 0.6), ("a:3", 0.5)]
    source_of = {key: key.split(":")[0] for key, _ in ranked}
    assert keep_sources(ranked, source_of, ["b"], 2) == [("b:1", 0.8), ("b:2", 0.6)]
    assert keep_sources(ranked, source_of, None, 2) == ranked[:2]
    assert keep_sources(ranked, source_of, [], 2) == ranked[:2]  # 빈 목록은 "좁히지 않음"이다


COMPONENT = '''import type { ReactNode } from 'react'

export interface ChipProps {
  /** 칩에 보일 글자 */
  label: string
  /**
   * 크기
   */
  size?: 'sm' | 'md'
  onRemove?: () => void
  style?: { color: string; gap: number }
}

/**
 * 칩 - 짧은 꼬리표
 */
export default function Chip({ label, size = 'md', onRemove }: ChipProps) {
  return null
}
'''


def test_parse_component_props_defaults_and_summary():
    c = parse_component(COMPONENT)
    assert c["name"] == "Chip" and c["summary"] == "칩"
    props = {p["name"]: p for p in c["props"]}
    assert list(props) == ["label", "size", "onRemove", "style"]  # 여러 줄 타입 안의 color, gap 은 prop 이 아니다
    assert props["label"]["optional"] is False and props["label"]["doc"] == "칩에 보일 글자"
    assert props["size"]["default"] == "'md'" and props["size"]["doc"] == "크기"
    assert props["onRemove"]["default"] is None


def test_flatten_tokens():
    data = {"$description": "무시", "color": {"brand": {"$type": "color", "$value": "#123456", "$description": "주색"},
                                            "gap": {"$value": {"x": 1}}}}
    rows = {r["name"]: r for r in flatten(data)}
    assert rows["color.brand"]["value"] == "#123456" and rows["color.brand"]["type"] == "color"
    assert rows["color.gap"]["value"] == '{"x": 1}'
    assert theme_of("packages/tokens/src/theme-demo.dark.tokens.json") == "theme-demo.dark"