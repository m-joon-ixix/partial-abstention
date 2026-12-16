"""Build and publish the post-training SFT splits from saved references."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from inference.common import ROOT, load_prompt, render_prompt

from .common import file_hash
from .sft_references import BUNDLED_SHARDS, SHARD_MANIFEST, atomic_write, nonempty, prose, split_rows


SPLIT_SIZES = {"sft": 14_000, "sft_val": 3_000}
VAL_SHA256 = "1aec0b2d4ae700f8cb74d4dda3e3db4ef23ec049b85edc168b7074c8ab2540e8"
PROMPT = ROOT / "prompts/evaluation/naive_prompt.txt"
DEFAULT_OUTPUT = ROOT / "outputs/sft/post-train-hub"


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def paired_rows(source, source_split, template, seen):
    rows = split_rows(source, source_split)
    expected = {row["id"] for row in rows}
    if seen & expected:
        raise ValueError(f"Duplicate source IDs across inputs: {source}")
    references = {}
    reference_path = source.with_name("references.jsonl")
    for record in read_jsonl(reference_path):
        identifier = record["id"]
        response = record["reference_response"]
        if identifier in references or identifier not in expected:
            raise ValueError(f"Duplicate or unknown reference ID {identifier!r} in {reference_path}")
        if not nonempty(response) or not prose(response):
            raise ValueError(f"Empty or non-prose reference for {identifier!r} in {reference_path}")
        references[identifier] = response
    if references.keys() != expected:
        raise ValueError(f"{len(expected - references.keys()):,} missing references in {reference_path}")
    seen.update(expected)
    return [{"x": render_prompt(template, row), "y": references[row["id"]]} for row in rows]


def build(train_root, val_source, output_dir):
    manifest = json.loads(SHARD_MANIFEST.read_text(encoding="utf-8"))  # shard ranges and checksums
    template = load_prompt(PROMPT)
    seen = set()
    train_pairs = []
    train_digest = sha256()
    for shard in manifest["shards"]:
        source = train_root / shard["file"]
        raw = source.read_bytes()
        if sha256(raw).hexdigest() != shard["sha256"] or len(train_pairs) != shard["start"]:
            raise ValueError(f"Source bytes or row offset differ from the manifest: {source}")
        train_digest.update(raw)
        train_pairs.extend(paired_rows(source, "train", template, seen))
        if len(train_pairs) != shard["stop"]:
            raise ValueError(f"Source row count differs from the manifest: {source}")
    if train_digest.hexdigest() != manifest["source_sha256"] or file_hash(val_source) != VAL_SHA256:
        raise ValueError("The train or validation source differs from the pinned release.")

    splits = {"sft": train_pairs, "sft_val": paired_rows(val_source, "val", template, seen)}
    if {name: len(rows) for name, rows in splits.items()} != SPLIT_SIZES:
        raise ValueError("The export must contain 14,000 train and 3,000 validation rows.")
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        path = data_dir / f"{name}.jsonl"
        atomic_write(path, (json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        print(f"{name}: {len(rows):,} rows → {path}")


def publish(repo_id, output_dir, splits):
    from tempfile import TemporaryDirectory

    from huggingface_hub import CommitOperationAdd, DatasetCard, HfApi, hf_hub_download

    files = {f"data/{split}.jsonl": output_dir / f"data/{split}.jsonl" for split in splits}
    for split, path in zip(splits, files.values()):
        rows = read_jsonl(path)
        if len(rows) != SPLIT_SIZES[split] or any(
            set(row) != {"x", "y"} or not all(nonempty(value) for value in row.values()) for row in rows
        ):
            raise ValueError(f"Unexpected row count or x/y schema: {path}")

    api = HfApi(token=True)
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    source = api.dataset_info(repo_id)
    with TemporaryDirectory(prefix="sft-publish-") as directory:
        if any(file.rfilename == "README.md" for file in source.siblings):
            card = DatasetCard.load(hf_hub_download(
                repo_id, "README.md", repo_type="dataset", revision=source.sha, token=True, cache_dir=directory
            ))
        else:
            card = DatasetCard("""---
license: cc-by-sa-4.0
language:
- en
---

# LLM Partial Abstention Post-Training

`x` is the naive prompt with its source passage and question. `y` is the
GPT-6 Luna reference response generated at medium reasoning effort.

Source data comes from the [LLM Partial Abstention dataset](https://huggingface.co/datasets/m-joon-ixix/llm-partial-abstention/tree/1de2222bda4ccb3cb06cfc014d0fcb074f5ca705)
under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and is
derived from [SQuAD 2.0](https://huggingface.co/datasets/rajpurkar/squad_v2).
""")
        configs = card.data.get("configs") or []
        default = next((entry for entry in configs if entry["config_name"] == "default"), None)
        if default is None:
            default = {"config_name": "default", "data_files": []}
            configs.append(default)
        mapping = default.setdefault("data_files", [])
        if not isinstance(mapping, list):
            raise ValueError("The destination's default configuration must use explicit split mappings.")
        for split in splits:
            entry = next((item for item in mapping if item["split"] == split), None)
            if entry is None:
                mapping.append({"split": split, "path": f"data/{split}.jsonl"})
            else:
                entry["path"] = f"data/{split}.jsonl"
        card.data.configs = configs
        card_file = Path(directory) / "README.md"
        card.save(card_file)

        operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=path) for name, path in files.items()]
        operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card_file))
        commit = api.create_commit(
            repo_id, repo_type="dataset", parent_commit=source.sha,
            commit_message="Publish SFT dataset splits", operations=operations,
        )
        for name, local in files.items():
            remote = hf_hub_download(
                repo_id, name, repo_type="dataset", revision=commit.oid, token=True, cache_dir=directory
            )
            if file_hash(Path(remote)) != file_hash(local):
                raise ValueError(f"Published file differs from local export: {name}")
        published_card = DatasetCard.load(hf_hub_download(
            repo_id, "README.md", repo_type="dataset", revision=commit.oid, token=True, cache_dir=directory
        ))
        if published_card.data.configs != configs:
            raise ValueError("Published split mappings differ from the requested mappings.")
        print(f"Verified {', '.join(splits)} at {commit.commit_url}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    exporter = commands.add_parser("build", help="Build both x/y splits from the pinned sources.")
    exporter.add_argument("--train-shards", type=Path, default=BUNDLED_SHARDS,
                          help="Folder with shard-XX/shard.jsonl and shard-XX/references.jsonl")
    exporter.add_argument("--val-source", type=Path, default=ROOT / "outputs/sft/val/val.jsonl")
    exporter.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    uploader = commands.add_parser("publish", help="Upload and verify the selected Hugging Face splits.")
    uploader.add_argument("--repo-id", required=True)
    uploader.add_argument("--split", nargs="+", choices=SPLIT_SIZES, default=list(SPLIT_SIZES))
    uploader.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.command == "build":
        build(args.train_shards, args.val_source, args.output_dir)
    else:
        publish(args.repo_id, args.output_dir, list(dict.fromkeys(args.split)))


if __name__ == "__main__":
    main()
