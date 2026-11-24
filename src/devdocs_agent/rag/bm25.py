"""BM25 색인. 파일로 저장하지 않고 검색을 시작할 때 DB 의 청크로 메모리에 만든다(M2 설계 결정)."""

import bm25s
import numpy as np


class BM25Index:
    def __init__(self, keys: list[str], docs_tokens: list[list[str]]):
        self.keys = keys
        self.retriever = bm25s.BM25()
        self.retriever.index(docs_tokens, show_progress=False)  # 이미 나눈 토큰 목록을 그대로 받는다

    def search(self, query_tokens: list[str], k: int) -> list[tuple[str, float]]:
        if not query_tokens:
            return []
        k = min(k, len(self.keys))
        idx, scores = self.retriever.retrieve([query_tokens], k=k, show_progress=False)
        return [(self.keys[int(i)], float(s)) for i, s in zip(np.ravel(idx), np.ravel(scores), strict=True) if s > 0]