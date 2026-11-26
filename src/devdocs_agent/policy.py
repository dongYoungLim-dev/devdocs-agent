"""config/policy.yaml(위험 도구 정책). 호스트(agent/approvals.py)와 MCP 서버가 같은 파일을 읽는다."""

from functools import cache

import yaml

from devdocs_agent.llm.profiles import ROOT


@cache
def load() -> dict:
    return yaml.safe_load((ROOT / "config/policy.yaml").read_text(encoding="utf-8"))