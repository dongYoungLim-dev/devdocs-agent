"""리랭커: 질문과 후보 청크를 한 쌍씩 읽어 다시 점수를 매긴다. 애플 GPU(MPS)에서 돈다."""

import os

# 모델은 HF 캐시에 이미 있다. Hugging Face 서버에 묻지 않게 기본을 오프라인으로 둔다.
# 이 값은 huggingface_hub 를 import 하는 순간 읽히므로 .env 가 아니라 import 보다 위에서 정한다.
# 모델을 처음 받을 때만 HF_HUB_OFFLINE=0 으로 실행한다.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from functools import cache

import torch
from sentence_transformers import CrossEncoder

MODEL = "BAAI/bge-reranker-v2-m3"
MAX_PAIRS = 100  # 후보는 RRF 순서로 100개까지만(설계서 12-4: 문서 순서로 자르면 성능이 떨어졌다)


@cache
def model() -> CrossEncoder:
    """처음 부를 때 한 번만 올린다(HF 캐시 2.1GB). max_length 는 줄이지 않는다(설계서 12-4)."""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return CrossEncoder(MODEL, device=device)


def rerank(query: str, candidates: list[tuple[str, str]]) -> list[tuple[str, float]]:
    """candidates: (chunk_key, 본문) 를 RRF 순서대로. 상위 MAX_PAIRS 개만 다시 점수를 매긴다."""
    head = candidates[:MAX_PAIRS]
    if not head:
        return []
    scores = model().predict([(query, text) for _, text in head], batch_size=16, show_progress_bar=False)
    return sorted(((key, float(s)) for (key, _), s in zip(head, scores, strict=True)), key=lambda kv: kv[1], reverse=True)