"""디자인 시스템 컴포넌트에서 props 를 뽑는다(구조 계층, 설계서 2-9 component_api).

대상 모양 (packages/ui/src/*.tsx 145개 중 134개가 interface, 11개가 type):
    export interface AccordionProps extends ... {
      /** 설명 */
      variant?: 'boxed' | 'flush'
    }
    /** 컴포넌트 설명 */
    export default function Accordion({ multiple = true, variant = 'boxed', ...rest }: AccordionProps) {
"""

import re

PROPS_START = re.compile(r"^export\s+(?:interface\s+(\w+)Props\b[^{]*|type\s+(\w+)Props\s*=[^{]*)\{", re.MULTILINE)
MEMBER = re.compile(r"^\s*(?:readonly\s+)?(\w+)(\??):\s*(.+?);?\s*$")
FUNC = re.compile(r"(/\*\*(?:(?!\*/).)*\*/\s*)?export\s+default\s+function\s+(\w+)\s*\(\s*\{(.*?)\}\s*[:)]", re.DOTALL)
DEFAULT = re.compile(r"(\w+)\s*=\s*([^,]+?)\s*(?:,|$)", re.MULTILINE)


def block_at(text: str, start: int) -> str:
    """start 의 '{' 와 짝이 맞는 '}' 까지. 타입 안의 { } 중첩을 센다."""
    depth = 0
    for i in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return text[start + 1: i]
    return text[start + 1:]


def parse_component(text: str) -> dict | None:
    m = PROPS_START.search(text)
    if not m:
        return None
    name = m.group(1) or m.group(2)
    body = block_at(text, m.end() - 1)
    props, doc, depth = [], [], 0
    for line in body.splitlines():
        s = line.strip()
        if depth == 0 and s.startswith("/**"):  # prop 위의 JSDoc 시작(한 줄짜리 /** … */ 도 여기서 끝난다)
            doc = [s.removeprefix("/**").removesuffix("*/").strip()]
            continue
        if depth == 0 and s.startswith("*"):  # JSDoc 가운데 줄과 닫는 */
            doc.append(s.removeprefix("*/").lstrip("* ").strip())
            continue
        mm = MEMBER.match(line) if depth == 0 else None
        if mm:
            props.append({"name": mm.group(1), "type": mm.group(3).rstrip(";"), "optional": mm.group(2) == "?",
                          "default": None, "doc": " ".join(d for d in doc if d) or None})
            doc = []
        depth += s.count("{") - s.count("}")  # 여러 줄짜리 타입 안의 줄은 prop 로 세지 않는다
    f = FUNC.search(text)
    summary = None
    if f:
        if f.group(1):
            summary = " ".join(x.strip(" *") for x in f.group(1).strip("/*").splitlines() if x.strip(" *")).split(" - ")[0]
        defaults = {k: v.strip() for k, v in DEFAULT.findall(f.group(3))}
        for p in props:
            p["default"] = defaults.get(p["name"])
    return {"name": name, "summary": summary, "props": props}