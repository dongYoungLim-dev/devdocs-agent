"""적재 공통 도구: 경로 정규화, 토큰 수 추정, 청크 키."""

import re
import unicodedata

HANGUL = re.compile(r"[가-힣]")


def nfc(s: str) -> str:
    """맥 파일 이름은 NFD(자모가 풀린 꼴)일 수 있다. 같은 경로가 둘로 잡히지 않게 NFC 로 맞춘다."""
    return unicodedata.normalize("NFC", s)


def est_tokens(text: str) -> int:
    """설계서 2-7 의 추정식: 한글 1.5자 = 1토큰, 그 밖 4자 = 1토큰. 실제 값은 usage.prompt_tokens 로 보정한다."""
    hangul = len(HANGUL.findall(text))
    return round(hangul / 1.5 + (len(text) - hangul) / 4)


def make_key(source: str, path: str, section: str, seen: dict[str, int]) -> str:
    """다시 적재해도 바뀌지 않는 청크 키. 같은 문서에 같은 section 이 또 나오면 ~1, ~2 를 붙인다."""
    base = f"{source}:{path}#{section}"
    n = seen.get(base, 0)
    seen[base] = n + 1
    return base if n == 0 else f"{base}~{n}"