"""Fetch and verify only the public assets used by the official metric adapters."""

import argparse
from pathlib import Path
import subprocess

from common import PACKAGE, read_json, sha256


def setup_assets():
    from huggingface_hub import hf_hub_download, snapshot_download

    lock = read_json(PACKAGE / "assets.lock.json")
    for name, source in lock["sources"].items():
        checkout = PACKAGE / "external" / name
        checkout.parent.mkdir(parents=True, exist_ok=True)
        if not (checkout / ".git").exists():
            subprocess.run(["git", "init", "-q", str(checkout)], check=True)
        head = subprocess.run(["git", "-C", str(checkout), "rev-parse", "--verify", "HEAD"],
                              capture_output=True, text=True)
        if head.stdout.strip() != source["revision"]:
            subprocess.run(["git", "-C", str(checkout), "fetch", "--depth", "1",
                            source["url"], source["revision"]], check=True)
            subprocess.run(["git", "-C", str(checkout), "checkout", "--detach", "FETCH_HEAD"], check=True)
    for name in ("alignscore", "roberta", "unieval"):
        asset = lock["models"][name]
        target = PACKAGE / "assets" / name
        if name == "alignscore":
            path = Path(hf_hub_download(asset["repo_id"], "AlignScore-base.ckpt",
                                        revision=asset["revision"], local_dir=target))
            expected = asset["checkpoint_sha256"]
        else:
            snapshot_download(
                asset["repo_id"], revision=asset["revision"], local_dir=target,
                allow_patterns=["*.json", "*.model", "*.txt", asset["weight_file"]], max_workers=4,
            )
            path = target / asset["weight_file"]
            expected = asset["weight_sha256"]
        if sha256(path) != expected:
            raise RuntimeError(f"Unexpected SHA-256 for {path}")
        print(f"Verified {name}: {asset['repo_id']}@{asset['revision']}", flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    setup_assets()
