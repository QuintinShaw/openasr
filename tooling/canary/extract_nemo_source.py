#!/usr/bin/env python3
"""Extract the local NVIDIA Canary-180M-Flash .nemo source for `model-pack import canary`.

Requires CPU PyTorch, safetensors, sentencepiece and PyYAML. No downloads.
PyTorch deserializes tensors only; archive paths are never unpacked to disk.
"""

import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile


LANGUAGES = ("spl_tokens", "en", "de", "es", "fr")
SPECIAL_PIECES = {"unk": "<unk>", "eos": "<|endoftext|>", "bos": "<|startoftranscript|>"}


def read_member(archive, name):
    matches = [member for member in archive.getmembers() if PurePosixPath(member.name).parts == (name,)]
    if len(matches) != 1 or not matches[0].isfile():
        raise ValueError(f"expected one regular root archive member {name!r}")
    return archive.extractfile(matches[0])


def collect_tokens(archive, config, sentencepiece):
    aggregate = config["tokenizer"]
    if aggregate["type"] != "agg" or aggregate["custom_tokenizer"]["_target_"].rsplit(".", 1)[-1] != "CanaryTokenizer":
        raise ValueError("expected the NeMo aggregate CanaryTokenizer")
    languages = aggregate["langs"]
    if set(languages) != set(LANGUAGES) or next(iter(languages)) != "spl_tokens":
        raise ValueError(f"unexpected Canary tokenizer languages: {list(languages)}")

    pieces = []
    offsets = {}
    # NeMo builds token_id_offset cumulatively in mapping insertion order, not
    # alphabetical order. Text pieces can repeat across component vocabularies.
    for language, subtokenizer in languages.items():
        scheme, separator, member = subtokenizer["model_path"].partition(":")
        if scheme != "nemo" or not separator or PurePosixPath(member).parts != (member,):
            raise ValueError(f"expected a standalone .nemo member for tokenizer {language!r}")
        with read_member(archive, member) as source:
            sp = sentencepiece.SentencePieceProcessor(model_proto=source.read())
        offsets[language] = len(pieces)
        pieces.extend(sp.id_to_piece(index) for index in range(sp.get_piece_size()))
        if language == "spl_tokens":
            special_ids = {name: pieces.index(piece) for name, piece in SPECIAL_PIECES.items()}
            special_ids["pad"] = config["loss"]["pad_id"]
            if special_ids != {"unk": 0, "pad": 2, "eos": 3, "bos": 4}:
                raise ValueError(f"unexpected Canary special IDs: {special_ids}")
    if len(pieces) != 5248 or len(pieces) != config["head"]["num_classes"]:
        raise ValueError(f"expected 5,248 Canary pieces matching the head, got {len(pieces)}")
    return {"pieces": pieces, "token_id_offset": offsets, "special_ids": special_ids}


def extract(source, destination):
    import sentencepiece
    import torch
    import yaml
    from safetensors.torch import save_file

    if source.suffix != ".nemo" or not source.is_file():
        raise ValueError("source must be a local .nemo archive")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"destination already exists: {destination}")
    with tempfile.TemporaryDirectory(prefix=".canary-extract-", dir=destination.parent) as temp:
        work = Path(temp)
        out = work / "source"
        out.mkdir()
        checkpoint = work / "model_weights.ckpt"
        with tarfile.open(source, "r:*") as archive:
            with read_member(archive, "model_config.yaml") as config_file:
                config = yaml.safe_load(config_file)
            tokenizer = collect_tokens(archive, config, sentencepiece)
            with read_member(archive, checkpoint.name) as member, checkpoint.open("wb") as output:
                shutil.copyfileobj(member, output, length=1024 * 1024)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        tensors = {}
        storages = set()
        for name, tensor in state.items():
            value = tensor.detach().contiguous()
            storage = value.untyped_storage().data_ptr()
            # Preserve both checkpoint names if the state dict aliases storage.
            tensors[name] = value.clone() if storage in storages else value
            storages.add(storage)
        save_file(tensors, out / "model.safetensors")
        keys = ("prompt_format", "sample_rate", "preprocessor", "encoder", "transf_encoder", "transf_decoder", "head")
        source_config = {key: config[key] for key in keys}
        source_config["model_type"] = "canary-180m-flash"
        for filename, data in (("config.json", source_config), ("tokenizer.json", tokenizer)):
            (out / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        out.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nemo", type=Path)
    parser.add_argument("source_dir", type=Path, help="new directory for the local import source")
    args = parser.parse_args()
    extract(args.nemo, args.source_dir)


if __name__ == "__main__":
    main()
