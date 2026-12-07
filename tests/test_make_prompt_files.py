"""Checks for scripts/make_prompt_files.py. CPU only.

Most tests use a made-up dataset with the same categories and counts as Spec-Bench.
The last tests use the real file, if LAB_DATASET points to it, and are skipped otherwise.
"""
import hashlib
import json
import os
import pathlib

import pytest
import yaml

import make_prompt_files as mpf

ROOT = pathlib.Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "configs" / "prompt_files.sha256"
REAL_DATASET = os.environ.get("LAB_DATASET")

COUNTS = {"summarization": 80, "qa": 80, "rag": 80, "math_reasoning": 80, "translation": 80,
          "coding": 10, "extraction": 10, "humanities": 10, "math": 10, "reasoning": 10,
          "roleplay": 10, "stem": 10, "writing": 10}


def fake_dataset(tmp_path, counts=COUNTS, duplicate_id=False):
    """A file shaped like Spec-Bench. Returns (path, its sha256)."""
    lines, qid = [], 1
    for category, n in counts.items():
        for _ in range(n):
            lines.append(json.dumps({"question_id": qid, "category": category,
                                     "turns": [f"{category} question {qid}"]}))
            qid += 1
    if duplicate_id:
        lines[-1] = lines[-1].replace(f'"question_id": {qid - 1}', '"question_id": 1')
    data = ("\n".join(lines) + "\n").encode()
    path = tmp_path / "question.jsonl"
    path.write_bytes(data)
    return str(path), hashlib.sha256(data).hexdigest()


def make(tmp_path, out="out", **kwargs):
    path, digest = fake_dataset(tmp_path, **kwargs)
    out_dir = tmp_path / out
    return path, out_dir, mpf.make_files(path, str(out_dir), expected_sha256=digest)


def records(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text().splitlines()]


def test_ten_files_with_240_prompts_each(tmp_path):
    _, out_dir, checksums = make(tmp_path)
    expected = [f"{w}_seed{s}.jsonl" for w in ("profile", "heldout") for s in range(5)]
    assert list(checksums) == expected
    assert sorted(p.name for p in out_dir.iterdir()) == sorted(expected)
    for name in expected:
        assert len(records(out_dir / name)) == 240


def test_each_file_holds_every_prompt_of_its_workload_once_and_nothing_else(tmp_path):
    dataset, out_dir, _ = make(tmp_path)
    original = records(dataset)
    for workload, categories in mpf.WORKLOADS.items():
        wanted = sorted(r["question_id"] for r in original if r["category"] in categories)
        for seed in mpf.SEEDS:
            got = [r["question_id"] for r in records(out_dir / f"{workload}_seed{seed}.jsonl")]
            assert sorted(got) == wanted
            assert len(set(got)) == len(got)


def test_the_two_workloads_share_no_prompt(tmp_path):
    _, out_dir, _ = make(tmp_path)
    profile = {r["question_id"] for r in records(out_dir / "profile_seed0.jsonl")}
    heldout = {r["question_id"] for r in records(out_dir / "heldout_seed0.jsonl")}
    assert not profile & heldout


def test_lines_are_copied_byte_for_byte(tmp_path):
    dataset, out_dir, _ = make(tmp_path)
    original = set(pathlib.Path(dataset).read_bytes().splitlines())
    for path in out_dir.iterdir():
        assert set(path.read_bytes().splitlines()) <= original


def test_making_the_files_twice_gives_identical_bytes(tmp_path):
    _, first_dir, first = make(tmp_path, out="first")
    _, second_dir, second = make(tmp_path, out="second")
    assert first == second
    for name in first:
        assert (first_dir / name).read_bytes() == (second_dir / name).read_bytes()


def test_different_seeds_give_different_orders(tmp_path):
    _, out_dir, _ = make(tmp_path)
    for workload in mpf.WORKLOADS:
        orders = {tuple(r["question_id"] for r in records(out_dir / f"{workload}_seed{s}.jsonl"))
                  for s in mpf.SEEDS}
        assert len(orders) == len(mpf.SEEDS)


def test_seed_0_is_shuffled_not_the_file_order(tmp_path):
    dataset, out_dir, _ = make(tmp_path)
    in_file_order = [r["question_id"] for r in records(dataset) if r["category"] in mpf.WORKLOADS["heldout"]]
    assert [r["question_id"] for r in records(out_dir / "heldout_seed0.jsonl")] != in_file_order


def test_a_wrong_dataset_checksum_stops(tmp_path):
    path, _ = fake_dataset(tmp_path)
    with pytest.raises(mpf.DesignError, match="checksum"):
        mpf.make_files(path, str(tmp_path / "out"), expected_sha256="0" * 64)


def test_an_unknown_category_stops(tmp_path):
    counts = dict(COUNTS, poetry=1)
    with pytest.raises(mpf.DesignError, match="not in any workload"):
        make(tmp_path, counts=counts)


def test_a_wrong_number_of_prompts_stops(tmp_path):
    counts = dict(COUNTS, rag=79)
    with pytest.raises(mpf.DesignError, match="heldout has 239"):
        make(tmp_path, counts=counts)


def test_a_duplicated_question_stops(tmp_path):
    with pytest.raises(mpf.DesignError, match="more than once"):
        make(tmp_path, duplicate_id=True)


def test_compare_finds_a_changed_or_missing_file():
    good = {"a.jsonl": "1" * 64, "b.jsonl": "2" * 64}
    assert mpf.compare(good, dict(good)) == []
    assert mpf.compare(dict(good, a="x"), good)                  # an extra file
    assert mpf.compare({"a.jsonl": "1" * 64}, good)              # a missing file
    assert mpf.compare(dict(good, **{"b.jsonl": "3" * 64}), good)  # a changed file


def test_the_manifest_layout_round_trips(tmp_path):
    _, _, checksums = make(tmp_path)
    path = tmp_path / "manifest"
    path.write_text(mpf.manifest_text(checksums))
    assert mpf.read_manifest(path) == checksums


def test_the_script_matches_the_config():
    config = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
    assert config["dataset"]["sha256"] == mpf.DATASET_SHA256
    for workload in ("profile", "heldout"):
        assert config["workloads"][workload]["categories"] == mpf.WORKLOADS[workload]
        assert config["workloads"][workload]["num_prompts"] == mpf.PROMPTS_PER_WORKLOAD
    assert config["seeds"] + config["escalation_seeds"] == mpf.SEEDS


# ---------------------------------------------------------------- the real Spec-Bench file
@pytest.mark.skipif(not REAL_DATASET, reason="set LAB_DATASET to the pinned question.jsonl")
def test_the_real_dataset_gives_the_committed_checksums(tmp_path):
    assert mpf.main([REAL_DATASET, str(tmp_path / "out"), "--check", str(MANIFEST)]) == 0


@pytest.mark.skipif(not REAL_DATASET, reason="set LAB_DATASET to the pinned question.jsonl")
def test_a_tampered_manifest_is_caught(tmp_path):
    bad = tmp_path / "manifest"
    lines = MANIFEST.read_text().splitlines()
    lines[0] = "0" * 64 + lines[0][64:]
    bad.write_text("\n".join(lines) + "\n")
    assert mpf.main([REAL_DATASET, str(tmp_path / "out"), "--check", str(bad)]) == 1
