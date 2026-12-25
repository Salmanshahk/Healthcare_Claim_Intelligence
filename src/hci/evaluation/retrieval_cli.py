from __future__ import annotations

import argparse
from pathlib import Path

from hci.evaluation.retrieval import (
    DEFAULT_GOLDEN_SET,
    DEFAULT_REPORT,
    evaluate_retrieval,
    load_golden_set,
    save_evaluation_report,
)
from hci.retrieval.hybrid_search import HybridPolicyRetriever


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate hybrid policy retrieval using a golden dataset."
    )
    parser.add_argument(
        "--golden-set",
        default=str(DEFAULT_GOLDEN_SET),
        help="Path to the golden evaluation JSON file.",
    )
    parser.add_argument(
        "--report",
        default=str(DEFAULT_REPORT),
        help="Output path for the JSON evaluation report.",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=10,
        help="Number of retrieval candidates to request.",
    )
    args = parser.parse_args()

    cases = load_golden_set(path=Path(args.golden_set))
    retriever = HybridPolicyRetriever()

    report = evaluate_retrieval(
        retriever=retriever,
        cases=cases,
        ks=(1, 3, 5),
        candidate_k=args.candidate_k,
    )

    report_path = save_evaluation_report(
        report,
        path=Path(args.report),
    )

    print("\n===== RETRIEVAL EVALUATION =====")
    print(f"Questions evaluated: {report['total_questions']}")

    for metric, value in report["metrics"].items():
        print(f"{metric}: {value:.4f}")

    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
