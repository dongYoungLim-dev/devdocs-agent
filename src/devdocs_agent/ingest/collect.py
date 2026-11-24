"""corpus.yaml 의 허용 목록대로 원본 파일을 모은다. 허용 목록 밖 경로는 열지 않는다."""

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml

from devdocs_agent.ingest.text import nfc

# 텍스트로 읽을 확장자. 글꼴(.woff2) 같은 이진 파일은 여기서 걸러진다
TEXT_SUFFIXES = {".md", ".tsx", ".ts", ".mjs", ".js", ".xml", ".sql", ".java", ".json", ".css"}


@dataclass
class Source:
    name: str
    kind: str
    root: Path
    egress: str  # allow | conditional | deny (설계서 v0.3 외부 전송 규칙)
    commit_sha: str | None
    dirty: bool | None


@dataclass
class SourceFile:
    source: Source
    path: str  # 출처 루트 기준 상대 경로(NFC)
    text: str
    sha256: str


def load_sources(corpus_yaml: Path) -> list[Source]:
    conf = yaml.safe_load(corpus_yaml.read_text(encoding="utf-8"))
    out = []
    for s in conf["sources"]:
        root = Path(s["source"]).expanduser()
        sha = _git(root, "rev-parse", "--short", "HEAD")
        dirty = bool(_git(root, "status", "--porcelain")) if sha else None
        out.append(Source(s["name"], s["kind"], root, s.get("egress", "deny"), sha, dirty))
    return out


def collect(corpus_yaml: Path) -> tuple[list[Source], list[SourceFile]]:
    conf = yaml.safe_load(corpus_yaml.read_text(encoding="utf-8"))
    sources = load_sources(corpus_yaml)
    files = []
    for src, s in zip(sources, conf["sources"], strict=True):
        picked = set()
        for pattern in s["include"]:
            picked |= {p for p in src.root.glob(pattern) if p.is_file()}
        for pattern in s.get("exclude", []):
            picked -= {p for p in src.root.glob(pattern) if p.is_file()}
        for p in sorted(picked):
            if p.suffix not in TEXT_SUFFIXES:
                continue
            raw = p.read_bytes()
            files.append(SourceFile(src, nfc(p.relative_to(src.root).as_posix()),
                                    raw.decode("utf-8", errors="replace"), hashlib.sha256(raw).hexdigest()))
    return sources, files


def _git(root: Path, *args: str) -> str | None:
    if not (root / ".git").exists():
        return None  # vault 노트는 git 이 아니다. 대신 파일 해시로 남긴다
    r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)
    return r.stdout.strip() if r.returncode == 0 else None