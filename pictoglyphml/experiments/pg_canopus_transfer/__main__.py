"""Run the Canopus transfer experiment without a GPU or database connection."""

import argparse
import os
from pathlib import Path

from .study import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rosetta", type=Path, required=True, help="Completed P27–P30 directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this experiment")
    parser.add_argument("--cache", type=Path, help="Canopus source cache, defaults to canopus-source-v1 beside output")
    parser.add_argument("--offline", action="store_true", help="Require both verified files to exist")
    args = parser.parse_args()
    os.umask(0o077)
    run(args.rosetta, args.cache or args.output.parent/"canopus-source-v1", args.output, args.offline)


if __name__ == "__main__":
    main()
