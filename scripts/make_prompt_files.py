"""Make the prompt files for the controlled runs (docs/experiment-design.md, sections 4 and 5).

It reads the pinned Spec-Bench file, splits it into the two workloads by category, and writes
one file per workload and seed. Each file holds all 240 prompts of its workload, in an order
shuffled with random.Random(seed). The runs then pass --disable-shuffle, so vLLM keeps that order.
This replaces vLLM 0.33.0's own shuffle, which ignores --seed for Spec-Bench.

Every line is copied byte for byte from the original file. Only the order changes.

Usage:
  python scripts/make_prompt_files.py DATASET OUT_DIR                    # write the files
  python scripts/make_prompt_files.py DATASET OUT_DIR --check MANIFEST    # write them, then compare checksums
  python scripts/make_prompt_files.py DATASET OUT_DIR --write-manifest MANIFEST

It stops with an error if anything does not match the design: the dataset checksum, the
categories, the number of prompts, or a duplicated or missing prompt.
"""
import argparse
import hashlib
import json
import os
import random
import sys

# These must match configs/experiment.yaml. A test checks that they do.
DATASET_SHA256 = "4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04"
WORKLOADS = {
    "profile": ["summarization", "qa", "coding", "extraction", "humanities", "math",
                "reasoning", "roleplay", "stem", "writing"],
    "heldout": ["rag", "math_reasoning", "translation"],
}
PROMPTS_PER_WORKLOAD = 240
SEEDS = [0, 1, 2, 3, 4]   # 0 to 2 for every condition, 3 and 4 only for escalation


class DesignError(Exception):
    """The data does not match what the design document says."""


def file_name(workload, seed):
    return f"{workload}_seed{seed}.jsonl"


def sha256_of(data):
    return hashlib.sha256(data).hexdigest()


def read_dataset(path, expected_sha256=DATASET_SHA256):
    """Return the dataset as a list of (raw line bytes, parsed record), in file order."""
    with open(path, "rb") as f:
        data = f.read()
    actual = sha256_of(data)
    if actual != expected_sha256:
        raise DesignError(f"dataset checksum is {actual}, expected {expected_sha256}")
    rows = []
    for raw in data.splitlines():
        if raw.strip():
            rows.append((raw, json.loads(raw)))
    return rows


def split_workloads(rows, workloads=WORKLOADS, per_workload=PROMPTS_PER_WORKLOAD):
    """Group the lines by workload, keeping file order. Check the split against the design."""
    owner = {}
    for name, categories in workloads.items():
        for category in categories:
            if category in owner:
                raise DesignError(f"category {category!r} is in both {owner[category]} and {name}")
            owner[category] = name

    groups = {name: [] for name in workloads}
    seen_ids = set()
    for raw, record in rows:
        category = record.get("category")
        if category not in owner:
            raise DesignError(f"category {category!r} is not in any workload")
        question_id = record.get("question_id")
        if question_id in seen_ids:
            raise DesignError(f"question_id {question_id} appears more than once")
        seen_ids.add(question_id)
        groups[owner[category]].append((raw, record))

    for name, group in groups.items():
        if len(group) != per_workload:
            raise DesignError(f"{name} has {len(group)} prompts, expected {per_workload}")
    return groups


def shuffled(group, seed):
    """The workload's lines in the order random.Random(seed) gives them."""
    order = list(group)
    random.Random(seed).shuffle(order)
    return order


def check_permutation(original, reordered, workload, categories):
    """The new order must hold exactly the same prompts: none added, none lost, none twice."""
    ids_before = sorted(record["question_id"] for _, record in original)
    ids_after = [record["question_id"] for _, record in reordered]
    if sorted(ids_after) != ids_before or len(set(ids_after)) != len(ids_after):
        raise DesignError(f"{workload}: the shuffled file is not the same set of prompts")
    for _, record in reordered:
        if record["category"] not in categories:
            raise DesignError(f"{workload}: found category {record['category']!r}")


def make_files(dataset_path, out_dir, seeds=SEEDS, expected_sha256=DATASET_SHA256,
               workloads=WORKLOADS, per_workload=PROMPTS_PER_WORKLOAD):
    """Write every file. Return {file name: sha256}, in a fixed order."""
    groups = split_workloads(read_dataset(dataset_path, expected_sha256), workloads, per_workload)
    os.makedirs(out_dir, exist_ok=True)
    checksums = {}
    for name in workloads:
        for seed in seeds:
            order = shuffled(groups[name], seed)
            check_permutation(groups[name], order, name, workloads[name])
            data = b"\n".join(raw for raw, _ in order) + b"\n"
            path = os.path.join(out_dir, file_name(name, seed))
            with open(path, "wb") as f:
                f.write(data)
            checksums[file_name(name, seed)] = sha256_of(data)
    return checksums


def manifest_text(checksums):
    """The same layout as sha256sum output: one 'checksum  file name' line per file."""
    return "".join(f"{digest}  {name}\n" for name, digest in checksums.items())


def read_manifest(path):
    result = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                digest, name = line.split()
                result[name] = digest
    return result


def compare(checksums, expected):
    """Return a list of problems. An empty list means every file matches."""
    problems = []
    for name in sorted(set(checksums) | set(expected)):
        if name not in expected:
            problems.append(f"{name}: not in the manifest")
        elif name not in checksums:
            problems.append(f"{name}: in the manifest but not made")
        elif checksums[name] != expected[name]:
            problems.append(f"{name}: checksum {checksums[name]}, manifest says {expected[name]}")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description="Make the per-seed prompt files.")
    parser.add_argument("dataset", help="the pinned Spec-Bench question.jsonl")
    parser.add_argument("out_dir", help="folder for the prompt files")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", metavar="MANIFEST", help="compare the files with this checksum list")
    group.add_argument("--write-manifest", metavar="MANIFEST", help="save the checksum list here")
    args = parser.parse_args(argv)

    try:
        checksums = make_files(args.dataset, args.out_dir)
    except DesignError as error:
        print(f"Stopped: {error}")
        return 1

    print(f"Wrote {len(checksums)} files to {args.out_dir}, {PROMPTS_PER_WORKLOAD} prompts each:")
    print(manifest_text(checksums), end="")

    if args.write_manifest:
        with open(args.write_manifest, "w") as f:
            f.write(manifest_text(checksums))
        print(f"Saved the checksums to {args.write_manifest}")
    if args.check:
        problems = compare(checksums, read_manifest(args.check))
        if problems:
            print("The files do not match the manifest. Do not run anything with them.")
            for problem in problems:
                print("  " + problem)
            return 1
        print(f"All {len(checksums)} files match {args.check}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
