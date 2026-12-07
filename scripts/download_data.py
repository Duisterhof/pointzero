"""Download one complete synthetic component and its indexes at an explicit revision."""

import argparse
import json

from huggingface_hub import snapshot_download

from pointzero.data import COMPONENTS, PINNED_REVISION, RELEASED_DATASET

SPLITS = {"train", "test", "test_similar", "test_unseen"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--revision",
        default=None,
        help=f"Immutable dataset commit. Defaults to {PINNED_REVISION}.",
    )
    parser.add_argument("--component", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    # snapshot_download succeeds silently when no pattern matches, so check here.
    if args.component not in COMPONENTS:
        parser.error(f"--component must be one of {', '.join(COMPONENTS)}")
    if args.split not in SPLITS:
        parser.error(f"--split must be one of {', '.join(sorted(SPLITS))}")
    revision = args.revision or PINNED_REVISION
    snapshot_download(
        RELEASED_DATASET,
        repo_type="dataset",
        revision=revision,
        local_dir=args.output,
        allow_patterns=[
            f"data/{args.component}/{args.split}/*.tar",
            f"index/{args.component}/{args.split}/*.parquet",
            f"manifests/shards/{args.component}/{args.split}/*.json",
            "manifests/source-inventory.json",
            "release-status.json",
            "LICENSE.md",
            "ATTRIBUTION.md",
        ],
    )
    print(json.dumps({"component": args.component, "split": args.split, "revision": revision}))


if __name__ == "__main__":
    main()
