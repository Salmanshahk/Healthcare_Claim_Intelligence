from __future__ import annotations

import argparse
import logging
import sys
from unittest import result

from hci.rag.context import build_policy_context
from hci.rag.generator import (
    RAGGenerationError,
    generate_policy_answer,
)
from hci.retrieval.hybrid_search import HybridPolicyRetriever


logger = logging.getLogger(__name__)


def ask_policy(
    question: str,
    top_k: int = 3,
    candidate_k: int = 6,
) -> dict:
    """
    Retrieve policy sections and generate a grounded answer.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k < 1 or candidate_k < 1:
        raise ValueError("top_k and candidate_k must be positive.")

    retriever = HybridPolicyRetriever()

    retrieved_chunks = retriever.search(
        question,
        top_k=top_k,
        candidate_k=candidate_k,
    )

    context, citations = build_policy_context(retrieved_chunks)

    # Never ask the LLM to answer without retrieved evidence.
    if not context.strip():
        return {
            "answer": (
                "The available policy documents do not provide "
                "enough information to answer this question."
            ),
            "citations": [],
            "model": None,
            "retrieved_chunks": 0,
        }

    result = generate_policy_answer(
        question=question,
        context=context,
    )

    return {
        **result,
        "citations": citations,
        "retrieved_chunks": len(citations),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Ask questions about healthcare policy documents."
    )

    parser.add_argument(
        "question",
        help="Natural-language healthcare policy question.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of final policy chunks to retrieve.",
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=6,
        help="Number of candidates considered by each retriever.",
    )

    args = parser.parse_args()

    if args.top_k < 1 or args.candidate_k < 1:
        parser.error("top-k and candidate-k must be positive.")

    try:
        result = ask_policy(
            question=args.question,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
        )

    except RAGGenerationError as exc:
        logger.error("Policy generation failed: %s", exc)
        print(f"\nError: {exc}", file=sys.stderr)
        sys.exit(1)

    except Exception:
        logger.exception("Unexpected policy question processing error.")
        print(
            "\nError: Unable to process the policy question.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Provider: {result.get('provider', 'unknown')}")

    print("\n===== POLICY ANSWER =====")
    print(result["answer"])

    print("\n===== SOURCE CITATIONS =====")

    if not result["citations"]:
        print("No supporting sources found.")
    else:
        for index, citation in enumerate(result["citations"], start=1):
            print(f"\n[SOURCE {index}]")
            print(f"Document: {citation['source']}")
            print(f"Page: {citation['page']}")
            print(f"Chunk ID: {citation['chunk_id']}")

    print("\n===== GENERATION METADATA =====")
    print(f"Provider: {result.get('provider', 'unknown')}")
    print(f"Model: {result['model'] or 'Not used'}")
    print(f"Retrieved sources: {result['retrieved_chunks']}")


if __name__ == "__main__":
    main()
