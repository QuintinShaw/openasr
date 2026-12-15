"""Replay Dolphin CTC pruning, teacher-forced rescoring and the winning text."""
from __future__ import annotations

from array import array
import hashlib
import json
import math
from pathlib import Path
import struct


class DolphinEvidenceError(ValueError):
    pass


def _fail(reason: str) -> None:
    raise DolphinEvidenceError(reason)


def _f32(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail("Dolphin score is not a finite f32")
    try:
        result = struct.unpack("<f", struct.pack("<f", value))[0]
    except (OverflowError, struct.error):
        _fail("Dolphin score is not a finite f32")
    if not math.isfinite(result):
        _fail("Dolphin score is not a finite f32")
    return result


def _uint(value: object, maximum: int) -> bool:
    return type(value) is int and 0 <= value < maximum


def _event(event: object, frame_count: int, max_vocab: int) -> dict:
    if not isinstance(event, dict) or set(event) != {
        "schema", "event", "beam_size", "blank_token_id", "vocab_size", "frames", "hypotheses", "best_token_ids",
        "prompt_token_ids", "eos_token_id",
    } or event.get("schema") != "openasr.gpu-correctness-trace.v1" or event.get("event") != "dolphin_ctc_beam_v1":
        _fail("Dolphin named beam proof is missing or malformed")
    vocab = event["vocab_size"]
    if event["beam_size"] != 10 or type(event["beam_size"]) is not int or type(vocab) is not int or not 10 <= vocab <= max_vocab or not _uint(event["blank_token_id"], vocab):
        _fail("Dolphin beam size, vocabulary or blank is invalid")
    prompt, eos = event["prompt_token_ids"], event["eos_token_id"]
    if (
        not _uint(eos, vocab) or eos == event["blank_token_id"]
        or not isinstance(prompt, list) or len(prompt) != 5
        or any(not _uint(n, vocab) or n in (eos, event["blank_token_id"]) for n in prompt)
        or len(set(prompt)) != 5
    ):
        _fail("Dolphin decoder prefix or EOS is invalid")
    frames = event["frames"]
    if not isinstance(frames, list) or len(frames) != frame_count or not frames:
        _fail("Dolphin beam proof does not cover every frame")
    for frame in frames:
        if not isinstance(frame, dict) or set(frame) != {"shortlist", "survivors_sha256"}:
            _fail("Dolphin frame is malformed")
        top = frame["shortlist"]
        digest = frame["survivors_sha256"]
        if not isinstance(top, list) or len(top) != 10 or any(not _uint(x, vocab) for x in top) or len(set(top)) != 10:
            _fail("Dolphin frame shortlist is invalid")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            _fail("Dolphin survivor digest is invalid")
    hyps = event["hypotheses"]
    if not isinstance(hyps, list) or len(hyps) != 10:
        _fail("Dolphin hypotheses are missing or unbounded")
    seen = set()
    for hyp in hyps:
        if not isinstance(hyp, dict) or set(hyp) != {"token_ids", "ctc_score", "attention_score", "combined_score"}:
            _fail("Dolphin hypothesis is malformed")
        tokens = hyp["token_ids"]
        if not isinstance(tokens, list) or len(tokens) > frame_count or any(not _uint(x, vocab) or x == event["blank_token_id"] for x in tokens) or tuple(tokens) in seen:
            _fail("Dolphin hypothesis tokens are invalid or duplicated")
        seen.add(tuple(tokens))
        _f32(hyp["ctc_score"])
        attention = _f32(hyp["attention_score"])
        if _f32(hyp["combined_score"]) != attention:
            _fail("Dolphin combined score violates ctc_weight=0")
    if hyps != sorted(hyps, key=lambda h: (-_f32(h["combined_score"]), h["token_ids"])):
        _fail("Dolphin attention hypotheses are not sorted")
    best = event["best_token_ids"]
    if not isinstance(best, list) or any(not _uint(x, vocab) for x in best) or best != hyps[0]["token_ids"]:
        _fail("Dolphin best tokens differ from top attention hypothesis")
    return event


def _log_add(a: float, b: float) -> float:
    if a == -math.inf: return b
    if b == -math.inf: return a
    hi, lo = (a, b) if a > b else (b, a)
    return hi + math.log(1.0 + math.exp(lo - hi))


def _f32_ulp_distance(a: float, b: float) -> int:
    def ordered(value: float) -> int:
        bits = struct.unpack("<i", struct.pack("<f", value))[0]
        return -0x80000000 - bits if bits < 0 else bits
    return abs(ordered(a) - ordered(b))


def check_frame_binding(token_trace: dict) -> None:
    steps = token_trace["steps"]
    refs = [token_trace["tokens"][i]["compute"] for i in steps]
    if not refs or any(ref[:4] != refs[0][:4] or ref[4] != i or ref[5] != len(steps) for i, ref in enumerate(refs)):
        _fail("Dolphin frames are not one contiguous CTC output")


def replay(event: object, token_trace: dict, logits_trace: dict, max_vocab: int) -> list[tuple]:
    """Return decoder input order before attention reorders hypotheses."""
    steps = token_trace["steps"]
    proof = _event(event, len(steps), max_vocab)
    if logits_trace["vocab_size"] != proof["vocab_size"]:
        _fail("Dolphin beam vocabulary differs from full logits")
    check_frame_binding(token_trace)
    blank = proof["blank_token_id"]
    cur = [((), (0.0, -math.inf))]
    for i, frame in enumerate(proof["frames"]):
        row = logits_trace["rows"][i]["values"]
        shortlist = frame["shortlist"]
        cutoff = sorted(row, reverse=True)[9]
        if any(row[j] < cutoff for j in shortlist):
            _fail("Dolphin shortlist is not a top-10 set of full logits")
        nxt = {}
        def add(prefix: tuple, side: int, score: float) -> None:
            pb, pnb = nxt.get(prefix, (-math.inf, -math.inf))
            nxt[prefix] = (_log_add(pb, score), pnb) if side == 0 else (pb, _log_add(pnb, score))
        for token in shortlist:
            ps = row[token]
            for prefix, (pb, pnb) in cur:
                if token == blank:
                    add(prefix, 0, _log_add(pb + ps, pnb + ps))
                elif prefix and prefix[-1] == token:
                    add(prefix, 1, pnb + ps)
                    add(prefix + (token,), 1, pb + ps)
                else:
                    add(prefix + (token,), 1, _log_add(pb + ps, pnb + ps))
        cur = sorted(nxt.items(), key=lambda item: (-_log_add(*item[1]), item[0]))[:10]
        encoded = json.dumps([list(prefix) for prefix, _ in cur], separators=(",", ":")).encode()
        if hashlib.sha256(encoded).hexdigest() != frame["survivors_sha256"]:
            _fail("Dolphin survivor beam digest does not replay")
    ctc = {prefix: _f32(_log_add(*values)) for prefix, values in cur}
    if {tuple(h["token_ids"]) for h in proof["hypotheses"]} != set(ctc):
        _fail("Dolphin final hypotheses do not match surviving CTC beam")
    for hyp in proof["hypotheses"]:
        actual = _f32(hyp["ctc_score"])
        expected = ctc[tuple(hyp["token_ids"])]
        # Rust and Python may use different platform libm implementations for
        # f64 exp/log. Permit at most two final f32 ULPs, not an open tolerance.
        if _f32_ulp_distance(actual, expected) > 2:
            _fail("Dolphin hypothesis CTC score does not replay")
    return list(ctc)


def compare(cpu: object, gpu: object, frame_count: int, max_vocab: int) -> None:
    a, b = _event(cpu, frame_count, max_vocab), _event(gpu, frame_count, max_vocab)
    if any(a[k] != b[k] for k in ("beam_size", "blank_token_id", "vocab_size", "prompt_token_ids", "eos_token_id")):
        _fail("Dolphin CPU/GPU beam identities differ")
    for left, right in zip(a["frames"], b["frames"], strict=True):
        if set(left["shortlist"]) != set(right["shortlist"]) or left["survivors_sha256"] != right["survivors_sha256"]:
            _fail("Dolphin CPU/GPU shortlist or surviving beam differs")
    if a["best_token_ids"] != b["best_token_ids"]:
        _fail("Dolphin CPU/GPU attention winner differs")


def verify_attention(token_trace: dict, logits_trace: dict, order: list[tuple]) -> None:
    """Replay score_hypothesis against the whole second native output."""
    proof = token_trace["dolphin_beam"]
    prefix = len(proof["prompt_token_ids"])
    vocab = proof["vocab_size"]
    rows = logits_trace.get("attention", {})
    count = sum(prefix + len(tokens) for tokens in order)
    if not rows or len(rows) != count:
        _fail("Dolphin requires every teacher-forced attention row")
    group = rows[0]["compute"][:4]
    if (
        group == token_trace["tokens"][0]["compute"][:4]
        or token_trace["output_read_bytes"].get(group) != count * vocab * 4
        or any(row["compute"] != group + (i, count) for i, row in rows.items())
    ):
        _fail("Dolphin attention rows lack a separate complete native readback")
    scores = {tuple(h["token_ids"]): h["attention_score"] for h in proof["hypotheses"]}
    cursor = 0
    ranking = []
    for tokens in order:
        # The first four rows are prompt-only. The last prefix position
        # predicts token zero and the last content position predicts EOS.
        cursor += prefix - 1
        score = 0.0
        for target in (*tokens, proof["eos_token_id"]):
            values = rows[cursor]["values"]
            maximum = max(values)
            # Native code rounds each subtraction to f32 before the f64
            # exponential, then rounds log(sum), the term and accumulator.
            centered = array("f", (value - maximum for value in values))
            normalizer = _f32(math.log(sum(map(math.exp, centered))))
            score = _f32(score + _f32(centered[target] - normalizer))
            cursor += 1
        if _f32_ulp_distance(score, _f32(scores[tokens])) > 2:
            _fail("Dolphin attention score does not replay from full logits")
        ranking.append((-score, tokens))
    if [key for _, key in sorted(ranking)] != list(scores):
        _fail("Dolphin replayed attention ranking differs")


def _tokenizer(pack_path: Path, vocab: int) -> dict:
    """Read only the public Dolphin GGUF v3 metadata after catalog hash verification."""
    with pack_path.open("rb") as source:
        def integer(width: int) -> int:
            data = source.read(width)
            if len(data) != width:
                _fail("truncated Dolphin metadata")
            return int.from_bytes(data, "little")

        def string() -> str:
            length = integer(8)
            if length > 4096 or source.tell() + length > 16 * 1024 * 1024:
                _fail("unbounded Dolphin tokenizer metadata")
            data = source.read(length)
            if len(data) != length:
                _fail("truncated Dolphin string")
            try:
                return data.decode()
            except UnicodeDecodeError:
                _fail("invalid Dolphin string")

        if source.read(4) != b"GGUF" or integer(4) != 3:
            _fail("invalid Dolphin GGUF version")
        integer(8)  # tensor count
        keys = integer(8)
        if keys > 256:
            _fail("unbounded Dolphin metadata")
        metadata = {}
        for _ in range(keys):
            key, kind = string(), integer(4)
            if key in metadata:
                _fail("duplicate Dolphin metadata key")
            if key == "tokenizer.ggml.tokens":
                if kind != 9 or integer(4) != 8 or integer(8) != vocab:
                    _fail("Dolphin pack vocabulary shape differs")
                metadata[key] = [string() for _ in range(vocab)]
            elif kind == 4:
                metadata[key] = integer(4)
            elif kind == 8:
                metadata[key] = string()
            else:
                _fail("unsupported Dolphin pack metadata")
    return metadata


def winning_pieces(pack_path: Path, model_id: str, proof: dict) -> list[str]:
    """Bind the signed witness to the exact pack without publishing the vocabulary."""
    metadata = _tokenizer(pack_path, proof["vocab_size"])
    table = metadata.get("tokenizer.ggml.tokens")
    if (
        not isinstance(table, list)
        or metadata.get("openasr.model.id") != model_id
        or metadata.get("openasr.model.family") != "dolphin"
        or metadata.get("ctc.blank_token_id") != proof["blank_token_id"]
        or metadata.get("dolphin.eos_token_id") != proof["eos_token_id"]
        or [table[i] for i in proof["prompt_token_ids"]] != ["<sos>", "<zh>", "<CN>", "<asr>", "<notimestamp>"]
    ):
        _fail("Dolphin prefix, vocabulary or control tokens differ from pack")
    return [table[i] for i in proof["best_token_ids"]]


def verify_text(proof: dict, pieces: object, transcript: object) -> None:
    if (
        not isinstance(pieces, list) or len(pieces) != len(proof["best_token_ids"])
        or any(not isinstance(p, str) or len(p) > 4096 for p in pieces)
        or not isinstance(transcript, dict)
    ):
        _fail("Dolphin winner is not bound to its text")
    known = {}
    text = ""
    for token, piece in zip(proof["best_token_ids"], pieces, strict=True):
        if known.setdefault(token, piece) != piece:
            _fail("Dolphin token resolves to conflicting pieces")
        if piece.startswith("<") and piece.endswith(">"):
            continue
        if piece.startswith("▁"):
            text += (" " if text else "") + piece[1:]
        else:
            text += piece
    if not text.strip() or transcript.get("text") != text or transcript.get("text_sha256") != hashlib.sha256(text.encode()).hexdigest():
        _fail("Dolphin transcript does not match the detokenized attention winner")
