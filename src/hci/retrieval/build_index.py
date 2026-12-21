
import argparse
import json
from pathlib import Path

from hci.retrieval.indexing import (
    DEFAULT_CHUNK_FILE,
    DEFAULT_INDEX_DIR,
    build_vector_index,
)


def main():
    parser = argparse.ArgumentParser(
        description="Build the healthcare policy FAISS index."
    )

    parser.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_CHUNK_FILE,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_INDEX_DIR,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")

    result = build_vector_index(
        chunk_file=args.chunks,
        output_dir=args.output,
        batch_size=args.batch_size,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path

from hci.retrieval.indexing import (
    DEFAULT_CHUNK_FILE,
    DEFAULT_INDEX_DIR,
    build_vector_index,
)


def main():
    parser = argparse.ArgumentParser(
        description="Build the healthcare policy FAISS index."
    )

    parser.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_CHUNK_FILE,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_INDEX_DIR,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")

    result = build_vector_index(
        chunk_file=args.chunks,
        output_dir=args.output,
        batch_size=args.batch_size,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
