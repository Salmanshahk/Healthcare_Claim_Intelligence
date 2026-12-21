import argparse
import json
from pathlib import Path
from hci.config import get_settings
from hci.data.synthetic import generate_synthetic_claims
from hci.data.ingest import ingest_claims_csv
from hci.documents.ingest import extract_document, save_document_json
from hci.logging_config import configure_logging


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    parser = argparse.ArgumentParser(prog="hci", description="Healthcare Claims Intelligence CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate-synthetic", help="Generate synthetic claims CSV")
    gen.add_argument("--rows", type=int, default=500)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--output", type=Path, default=settings.synthetic_dir / "claims_synthetic.csv")
    ingest = sub.add_parser("ingest-claims", help="Validate and normalize a canonical claims CSV")
    ingest.add_argument("input", type=Path)
    ingest.add_argument("--output", type=Path, default=settings.processed_dir / "claims_normalized.csv")
    doc = sub.add_parser("ingest-document", help="Extract PDF/TXT/MD to JSON")
    doc.add_argument("input", type=Path)
    doc.add_argument("--output", type=Path, default=settings.processed_dir / "documents")
    args = parser.parse_args()
    if args.command == "generate-synthetic":
        df = generate_synthetic_claims(args.output, args.rows, args.seed)
        print(json.dumps({"output": str(args.output), "rows": len(df), "synthetic": True}, indent=2))
    elif args.command == "ingest-claims":
        print(json.dumps(ingest_claims_csv(args.input, args.output), indent=2, default=str))
    elif args.command == "ingest-document":
        payload = extract_document(args.input)
        target = args.output / f"{args.input.stem}.json"
        save_document_json(payload, target)
        print(json.dumps({"output": str(target), "characters": len(payload["text"])}, indent=2))


if __name__ == "__main__":
    main()
