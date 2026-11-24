"""적재 전 검사(설계서 3-3, v0.3). 비밀은 파일째 건너뛰고, 연락처는 값을 가리고, 외부 전송 불가는 표시한다."""

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Rules:
    skip: dict[str, re.Pattern]  # 걸리면 파일을 적재하지 않는다
    mask: dict[str, re.Pattern]  # 걸린 값만 [이름] 으로 가린다
    mask_allow: re.Pattern | None  # 가리지 않는 예시 값(example.com, 010-1234-5678 등)
    no_egress: dict[str, re.Pattern]  # 걸리면 적재하되 외부 LLM 으로 보내지 않는다


@dataclass
class Verdict:
    skip_reason: str | None = None
    text: str = ""
    masked: dict[str, int] = field(default_factory=dict)
    no_egress_reason: str | None = None


def load_rules(path: Path) -> Rules:
    conf = yaml.safe_load(path.read_text(encoding="utf-8"))
    comp = lambda d: {k: re.compile(v) for k, v in (d or {}).items()}
    allow = conf.get("mask_allow")
    return Rules(comp(conf.get("skip")), comp(conf.get("mask")), re.compile(allow) if allow else None,
                 comp(conf.get("no_egress")))


def has_secret(text: str) -> bool:
    """gitleaks 규칙으로 비밀정보를 찾는다. 파일 경로가 아니라 내용을 stdin 으로 넘겨, 허용 목록 밖은 열지 않는다."""
    r = subprocess.run(["gitleaks", "stdin", "--no-banner", "--log-level", "error", "--redact"],
                       input=text.encode(), capture_output=True, check=False)
    return r.returncode == 1


def check(text: str, rules: Rules) -> Verdict:
    if has_secret(text):
        return Verdict(skip_reason="secret")
    for name, pat in rules.skip.items():
        if pat.search(text):
            return Verdict(skip_reason=name)
    masked = {}
    for name, pat in rules.mask.items():
        def repl(m: re.Match, name: str = name) -> str:
            if rules.mask_allow and rules.mask_allow.fullmatch(m.group(0)):
                return m.group(0)
            masked[name] = masked.get(name, 0) + 1
            return f"[{name}]"
        text = pat.sub(repl, text)
    reason = next((n for n, p in rules.no_egress.items() if p.search(text)), None)
    return Verdict(text=text, masked=masked, no_egress_reason=reason)


INSERT_LITERAL = re.compile(r"INSERT\s+INTO\s+\S+[^;]*?\bVALUES\s*\((?![^)]*#\{)", re.IGNORECASE)


def has_data_insert(text: str) -> bool:
    """마이그레이션의 INSERT ... VALUES (값). 매퍼의 VALUES (#{...}) 는 코드라서 걸리지 않는다."""
    return bool(INSERT_LITERAL.search(text))