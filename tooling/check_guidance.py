"""Check source guidance, internal doc links/anchors, and CLI guides, without building Rust."""

from pathlib import Path
import re
import shlex

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = "crates/openasr-core/src/models/retired_guidance.txt"
GUIDES = "skills/openasr/references"

_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`]*`")
_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.*)$")


def _gfm_slug(heading: str) -> str:
    """Compute a GitHub-Flavored Markdown anchor slug for a heading."""
    text = heading.strip().lower()
    text = re.sub(r"`([^`]*)`", r"\1", text)
    # Remove punctuation except spaces, hyphens, and underscores (GFM keeps hyphens
    # and drops punctuation such as em-dashes, leaving adjacent spaces as '--').
    text = re.sub(r"[^\w\s\-\u4e00-\u9fff]", "", text)
    text = text.replace(" ", "-")
    return text


def _heading_anchors(text: str) -> set[str]:
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    in_fence = False
    for raw in text.splitlines():
        if raw.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = _HEADING_RE.match(raw)
        if not m:
            continue
        base = _gfm_slug(m.group(1))
        if not base:
            continue
        n = counts.get(base, 0)
        counts[base] = n + 1
        anchors.add(base if n == 0 else f"{base}-{n}")
    return anchors


def _iter_doc_files(root: Path) -> list[Path]:
    candidates: list[Path] = []
    for name in (
        "AGENTS.md",
        "ARCHITECTURE.md",
        "CONTRIBUTING.md",
        "README.md",
        "README.zh-CN.md",
        "RELEASING.md",
        "SECURITY.md",
    ):
        p = root / name
        if p.is_file():
            candidates.append(p)
    for rel_dir in ("docs", "docs/format", "docs/design", "skills/openasr", "skills/openasr/references"):
        d = root / rel_dir
        if d.is_dir():
            candidates.extend(sorted(p for p in d.iterdir() if p.is_file() and p.suffix == ".md"))
    return sorted(set(candidates))


def check_links(root: Path) -> list[str]:
    errors: list[str] = []
    anchor_cache: dict[Path, set[str]] = {}

    def get_anchors(path: Path) -> set[str]:
        if path not in anchor_cache:
            anchor_cache[path] = _heading_anchors(path.read_text(encoding="utf-8", errors="replace"))
        return anchor_cache[path]

    for doc in _iter_doc_files(root):
        rel_doc = doc.relative_to(root).as_posix()
        text = doc.read_text(encoding="utf-8", errors="replace")
        stripped = _INLINE_CODE_RE.sub("", _FENCE_RE.sub("", text))
        for m in _LINK_RE.finditer(stripped):
            target = m.group(1)
            if target.startswith(("http://", "https://", "mailto:", "tel:", "data:")):
                continue
            if target.startswith("#"):
                anc = target[1:].lower()
                if anc and anc not in get_anchors(doc):
                    errors.append(f"{rel_doc}: broken local anchor {target}")
                continue
            path_part, _, anc_part = target.partition("#")
            if not path_part:
                continue
            resolved = (doc.parent / path_part).resolve()
            try:
                resolved.relative_to(root.resolve())
            except ValueError:
                errors.append(f"{rel_doc}: link escapes repository root ({target})")
                continue
            if not resolved.exists():
                errors.append(f"{rel_doc}: broken link target {target}")
                continue
            if anc_part and resolved.is_file() and resolved.suffix == ".md":
                if anc_part.lower() not in get_anchors(resolved):
                    errors.append(f"{rel_doc}: broken anchor {target}")
    return errors


def check(root: Path) -> list[str]:
    errors = []
    paths, retired = (root / CONTRACT).read_text(encoding="utf-8").strip().split("\n\n")
    for name in paths.splitlines():
        text = (root / name).read_text(encoding="utf-8")
        for symbol in retired.splitlines():
            if symbol in text:
                errors.append(f"{name}: retired API {symbol}")

    for topic, required in (
        ("first-transcription", {"transcribe"}),
        ("workflows", {"transcribe", "align", "live"}),
        ("http-api", set()),
    ):
        guide = root / GUIDES / f"{topic}.md"
        text = guide.read_text(encoding="utf-8")
        if not text.strip():
            errors.append(f"{guide}: empty CLI guide")
        # Only executable examples in shell fences. No commands are executed.
        shell = False
        found = set()
        for line_no, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if line.startswith("```"):
                shell = line in {"```bash", "```sh", "```shell"}
                continue
            if not shell or "openasr" not in line:
                continue
            lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
            lexer.whitespace_split = True
            args = list(lexer)
            calls = [i for i, arg in enumerate(args[:-1])
                     if Path(arg).name == "openasr"
                     and args[i + 1] in {"transcribe", "align", "live"}]
            if not calls:
                continue
            if calls != [0] or any(set(arg) <= set(";&|") for arg in args if arg):
                errors.append(f"{guide}:{line_no}: use a single direct command per example")
                continue
            found.add(args[1])
            if "--offline" not in args[:args.index("--") if "--" in args else None] or {"--yes", "-y"}.intersection(args):
                errors.append(f"{guide}:{line_no}: example must run offline without auto-consent")
        for missing in sorted(required - found):
            errors.append(f"{guide}: missing {missing} example")

    errors.extend(check_links(root))
    return errors


if __name__ == "__main__":
    problems = check(ROOT)
    if problems:
        raise SystemExit("\n".join(problems))
