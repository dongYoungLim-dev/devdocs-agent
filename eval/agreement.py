"""채점기 일치율(설계서 4-2, 10장 위험 12): 사람이 15문항을 따로 채점해 채점 모델의 판정과 맞춰 본다.

1) 표본 만들기: uv run python eval/agreement.py make results/answer-YYYYMMDD-HHMM.jsonl
   → 같은 폴더에 answer-...-human.jsonl 을 쓴다. 각 줄의 "human" 을 true(정답) 또는 false 로 채운다.
     채점 모델의 판정은 이 파일에 넣지 않는다. 보고 채점하면 그 판정을 따라가기 쉽다.
2) 맞춰 보기: uv run python eval/agreement.py score results/answer-YYYYMMDD-HHMM.jsonl
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

SAMPLE = 15
SEED = 0  # 표본을 다시 만들어도 같은 문항이 나오게 고정한다


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()[1:] if line.strip()]


def human_path(result: Path) -> Path:
    return result.with_name(result.stem + "-human.jsonl")


def make(result: Path, answers: dict) -> None:
    judged = [r for r in read(result) if "judge" in r]  # 채점 모델이 판정한 문항만(거절, 답 없음 문항은 규칙으로 정했다)
    picked = random.Random(SEED).sample(judged, min(SAMPLE, len(judged)))
    out = human_path(result)
    if out.exists():
        sys.exit(f"{out} 가 이미 있다. 채운 값을 덮어쓰지 않게 멈춘다")
    with out.open("w", encoding="utf-8") as f:
        for r in sorted(picked, key=lambda r: r["id"]):
            line = {"id": r["id"], "question": answers[r["id"]]["question"], "facts": answers[r["id"]]["facts"],
                    "answer": r["answer"], "human": None}
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(f"{len(picked)}문항 → {out}")


def score(result: Path) -> None:
    machine = {r["id"]: r["correct"] for r in read(result) if "judge" in r}
    human = [json.loads(line) for line in human_path(result).read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(h["human"] is None for h in human):
        sys.exit("human 칸이 빈 문항이 있다")
    pairs = [(h["human"], machine[h["id"]]) for h in human]
    same = sum(a == b for a, b in pairs)
    n = Counter(pairs)  # (사람, 채점기) 짝마다 문항 수
    print(f"일치율 {same / len(pairs):.2f} ({same}/{len(pairs)})  * 채점 실패(None)는 불일치로 센다")
    print("| | 채점기 정답 | 채점기 오답 |\n|---|---|---|")
    print(f"| 사람 정답 | {n[True, True]} | {n[True, False]} |\n| 사람 오답 | {n[False, True]} | {n[False, False]} |")
    for h, (a, b) in zip(human, pairs, strict=True):
        if a != b:
            print(f"  불일치 {h['id']}: 사람 {a}, 채점기 {b}")


def main() -> int:
    cmd, result = sys.argv[1], Path(sys.argv[2])
    if cmd == "make":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from check_gold import load_set
        meta = json.loads(result.read_text(encoding="utf-8").splitlines()[0])["meta"]
        sets = result.parent.parent / "sets"
        questions = {q["id"]: q for q in load_set(sets / "retrieval.v1.jsonl")}
        answers = {a["id"]: questions[a["id"]] | a for a in load_set(sets / meta["set"])}
        make(result, answers)
    elif cmd == "score":
        score(result)
    else:
        sys.exit("make 또는 score")
    return 0


if __name__ == "__main__":
    sys.exit(main())