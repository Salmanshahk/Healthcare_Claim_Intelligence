
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hci.documents.pipeline import process_document


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract and chunk payer policy documents."
    )

    parser.add_argument(
        "input",
        type=Path,
        help="Path to a PDF, TXT, or Markdown document.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/documents"),
    )

    parser.add_argument("--chunk-size", type=int, default=1200)
    parser.add_argument("--overlap", type=int, default=200)

    args = parser.parse_args()

    result = process_document(
        input_path=args.input,
        output_dir=args.output_dir,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
