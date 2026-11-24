"""디자인 토큰(packages/tokens/src/*.tokens.json) 을 (이름, 테마, 값) 행으로 편다. $value 가 있는 노드가 토큰이다."""

import json


def flatten(data: dict, prefix: str = "") -> list[dict]:
    out = []
    for key, node in data.items():
        if key.startswith("$") or not isinstance(node, dict):
            continue
        name = f"{prefix}{key}"
        if "$value" in node:
            out.append({"name": name, "value": json.dumps(node["$value"], ensure_ascii=False)
            if not isinstance(node["$value"], str) else node["$value"],
                        "type": node.get("$type"), "doc": node.get("$description")})
        out.extend(flatten(node, name + "."))
    return out


def theme_of(path: str) -> str:
    """packages/tokens/src/theme-warm.dark.tokens.json → theme-warm.dark"""
    return path.rsplit("/", 1)[-1].removesuffix(".tokens.json")