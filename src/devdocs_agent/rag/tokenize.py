"""BM25 토큰화. 한국어는 kiwi 형태소, 코드 식별자는 camelCase·snake_case 를 쪼갠다(설계서 2-3)."""

import re
from functools import cache

from kiwipiepy import Kiwi

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
# 검색에 쓰는 품사: 일반·고유 명사, 동사·형용사 어간, 어근, 숫자. 조사와 어미는 버린다
KEEP_TAGS = ("NNG", "NNP", "VV", "VA", "XR", "SN")


@cache
def kiwi() -> Kiwi:
    return Kiwi()  # 사전을 읽는 데 1~2초 걸려서 한 번만 만든다


def split_ident(word: str) -> list[str]:
    """updateLeaveBalance → [updateleavebalance, update, leave, balance]. 통째와 조각을 함께 넣는다."""
    parts = [p.lower() for chunk in word.split("_") for p in CAMEL.findall(chunk)]
    whole = word.lower()
    return [whole] + [p for p in parts if p != whole] if len(parts) > 1 else [whole]


def tokenize(text: str) -> list[str]:
    tokens = [t for w in IDENT.findall(text) for t in split_ident(w)]
    korean = IDENT.sub(" ", text)
    tokens += [t.form.lower() for t in kiwi().tokenize(korean) if t.tag in KEEP_TAGS]
    return tokens


def tokenize_plain(text: str) -> list[str]:
    """S0 기준선: 공백으로만 나눈다."""
    return text.lower().split()