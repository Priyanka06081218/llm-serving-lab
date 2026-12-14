"""Make sure the pod runs exactly the vLLM commit we read, or stop.

    python install_check.py find-wheel <commit>    # prints a requirements line: the wheel URL and its hash
    python install_check.py pin-wheel <commit> <evidence-dir>  # same, hashing it ourselves if the index has no hash
    python install_check.py verify <commit>        # exits 1 if the install is not that commit

Installing from an extra package index can quietly pick a different build (for
example a release from PyPI). So the run installs one exact wheel URL found here.
find-wheel prints it as a requirements line, "vllm @ <url> --hash=sha256:<hash>",
using the hash the index publishes; uv checks hashes in a requirements file and
refuses a file that does not match (tested with uv 0.11.32). If the index gives no
hash, find-wheel stops.

vLLM's nightly index publishes no hashes (checked on 14 Dec 2026 for b0632a4), so the
run uses pin-wheel: it downloads the wheel once over HTTPS, computes its sha256, writes
the URL and hash to <evidence-dir>/wheel_provenance.json, and prints the requirements
line with that hash. uv then downloads the same URL and refuses unless the bytes match,
so what gets installed is provably the file recorded in the evidence. It cannot prove
the file is what vLLM's CI built; nothing published allows that. verify then checks what
is really installed:
  - the version carries the commit, as nightly versions do: "...+g<first 9 characters>"
  - the package metadata records that it came from that commit's wheel URL
  - vllm.__version__ agrees with the package metadata
  - PyTorch was built for CUDA 13.2 (the default nightly variant) and sees a GPU
If any check fails the run stops. It never falls back to another commit.
"""
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.parse
import urllib.request

INDEX = "https://wheels.vllm.ai/{commit}/vllm/"
EXPECTED_CUDA = "13.2"


def marker(commit):
    return "+g" + commit[:9]


def wheel_from_index(html, commit, index_url):
    """The one Linux x86_64 vllm wheel built from `commit`: (absolute URL, sha256 or None)."""
    found = []
    for href, frag in re.findall(r'href="([^"#]+\.whl)(#[^"]*)?"', html):
        name = urllib.parse.unquote(href.rsplit("/", 1)[-1])
        if name.startswith("vllm-") and marker(commit) in name and "x86_64" in name:
            m = re.search(r"sha256=([0-9a-f]{64})", frag or "")
            found.append((urllib.parse.urljoin(index_url, href), m.group(1) if m else None))
    if len(found) != 1:
        raise SystemExit(f"expected one x86_64 wheel for {commit[:9]} in {index_url}, found {len(found)}")
    return found[0]


def requirement_line(url, sha256):
    """A requirements line uv will check, or stop if the index published no hash."""
    if not sha256:
        raise SystemExit(f"the index gives no sha256 for {url}; stopping rather than installing unchecked")
    return f"vllm @ {url} --hash=sha256:{sha256}"


def sha256_of_download(url, fetch=None):
    """Download url to a temporary file (outside the evidence) and return its sha256."""
    h = hashlib.sha256()
    if fetch is not None:
        h.update(fetch(url))
        return h.hexdigest()
    with tempfile.TemporaryFile(dir="/tmp") as tmp, urllib.request.urlopen(url, timeout=600) as r:
        for chunk in iter(lambda: r.read(1 << 20), b""):
            h.update(chunk)
            tmp.write(chunk)
    return h.hexdigest()


def pin_wheel(html, commit, index_url, evidence_dir, fetch=None):
    """Requirements line with a hash; records where the hash came from in the evidence."""
    url, sha = wheel_from_index(html, commit, index_url)
    source = "published by the index"
    if not sha:
        sha = sha256_of_download(url, fetch)
        source = "computed from our own download over HTTPS; the index publishes no hash"
    os.makedirs(evidence_dir, exist_ok=True)
    with open(os.path.join(evidence_dir, "wheel_provenance.json"), "w") as f:
        json.dump({"commit": commit, "index": index_url, "url": url, "sha256": sha, "source": source}, f, indent=1)
    return requirement_line(url, sha)


def problems(commit, version, module_version, direct_url, torch_cuda, gpu_ok):
    """Everything wrong with an install, as plain sentences. Empty means it is the pinned commit."""
    out = []
    if marker(commit) not in (version or ""):
        out.append(f"installed version {version!r} does not carry {marker(commit)!r}")
    if module_version != version:
        out.append(f"vllm.__version__ {module_version!r} differs from the package metadata {version!r}")
    url = (direct_url or {}).get("url", "")
    if commit not in url:
        out.append(f"the package was not installed from this commit's wheel (direct_url: {url!r})")
    if not (torch_cuda or "").startswith(EXPECTED_CUDA):
        out.append(f"PyTorch is built for CUDA {torch_cuda!r}, expected {EXPECTED_CUDA}")
    if not gpu_ok:
        out.append("PyTorch does not see a GPU")
    return out


def live_facts():
    """Read what is actually installed on this machine."""
    from importlib import metadata

    import torch
    import vllm
    dist = metadata.distribution("vllm")
    raw = dist.read_text("direct_url.json")
    return {"version": dist.version, "module_version": vllm.__version__,
            "direct_url": json.loads(raw) if raw else None,
            "torch_cuda": torch.version.cuda, "gpu_ok": torch.cuda.is_available()}


def main(argv):
    if not argv or argv[0] not in ("find-wheel", "pin-wheel", "verify") or \
            len(argv) != (3 if argv[0] == "pin-wheel" else 2):
        raise SystemExit(__doc__)
    mode, commit = argv[0], argv[1]
    if len(commit) != 40:
        raise SystemExit("give the full 40-character commit")
    if mode in ("find-wheel", "pin-wheel"):
        index = INDEX.format(commit=commit)
        with urllib.request.urlopen(index, timeout=60) as r:
            html = r.read().decode()
        if mode == "find-wheel":
            print(requirement_line(*wheel_from_index(html, commit, index)))
        else:
            print(pin_wheel(html, commit, index, argv[2]))
        return
    facts = live_facts()
    print(json.dumps(facts, indent=1))
    bad = problems(commit, **facts)
    if bad:
        print("STOP: this is not the pinned vLLM build:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print(f"OK: vLLM {facts['version']} from commit {commit[:9]}, CUDA {facts['torch_cuda']}")


if __name__ == "__main__":
    main(sys.argv[1:])
