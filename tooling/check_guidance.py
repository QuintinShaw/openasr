"""Check source guidance and the guides compiled into the CLI, without building Rust."""

from pathlib import Path
import shlex

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = "crates/openasr-core/src/models/retired_guidance.txt"
GUIDES = "skills/openasr/references"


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
    return errors


if __name__ == "__main__":
    problems = check(ROOT)
    if problems:
        raise SystemExit("\n".join(problems))
