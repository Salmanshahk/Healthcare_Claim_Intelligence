from __future__ import annotations

import time
import argparse
import logging
import sys
from unittest import result
import uuid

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
    request_id: str | None = None,
) -> dict:
    """
    Retrieve policy sections and generate a grounded answer.
    Record safe operational metrics without logging question or policy content.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k < 1 or candidate_k < 1:
        raise ValueError("top_k and candidate_k must be positive.")

    request_id = request_id or uuid.uuid4().hex
    total_start = time.perf_counter()

    logger.info(
        "rag_request_started request_id=%s top_k=%d candidate_k=%d",
        request_id,
        top_k,
        candidate_k,
    )

    retriever = HybridPolicyRetriever()

    retrieval_start = time.perf_counter()

    try:
        retrieved_chunks = retriever.search(
            question,
            top_k=top_k,
            candidate_k=candidate_k,
        )
    except Exception as exc:
        logger.error(
            "rag_retrieval_failed request_id=%s error_type=%s",
            request_id,
            type(exc).__name__,
        )
        raise

    retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

    context, citations = build_policy_context(retrieved_chunks)

    logger.info(
        "rag_retrieval_completed request_id=%s duration_ms=%.2f "
        "retrieved_chunks=%d",
        request_id,
        retrieval_ms,
        len(citations),
    )

    if not context.strip():
        total_ms = (time.perf_counter() - total_start) * 1000

        logger.warning(
            "rag_generation_skipped request_id=%s reason=no_evidence "
            "total_duration_ms=%.2f",
            request_id,
            total_ms,
        )

        return {
            "answer": (
                "The available policy documents do not provide "
                "enough information to answer this question."
            ),
            "citations": [],
            "model": None,
            "provider": None,
            "retrieved_chunks": 0,
            "retrieval_duration_ms": round(retrieval_ms, 2),
            "generation_duration_ms": 0.0,
            "total_duration_ms": round(total_ms, 2),
            "request_id": request_id
        }

    generation_start = time.perf_counter()

    try:
        result = generate_policy_answer(
            question=question,
            context=context,
        )
    except Exception as exc:
        generation_ms = (
            time.perf_counter() - generation_start
        ) * 1000

        logger.error(
            "rag_generation_failed request_id=%s error_type=%s "
            "generation_duration_ms=%.2f",
            request_id,
            type(exc).__name__,
            generation_ms,
        )
        raise

    generation_ms = (time.perf_counter() - generation_start) * 1000
    total_ms = (time.perf_counter() - total_start) * 1000

    logger.info(
        "rag_generation_completed request_id=%s provider=%s model=%s "
        "generation_duration_ms=%.2f citation_count=%d",
        request_id,
        result.get("provider", "unknown"),
        result.get("model") or "unknown",
        generation_ms,
        len(result.get("citations", [])),
    )

    logger.info(
        "rag_request_completed request_id=%s total_duration_ms=%.2f",
        request_id,
        total_ms,
    )

    return {
        **result,
        "citations": citations,
        "retrieved_chunks": len(citations),
        "retrieval_duration_ms": round(retrieval_ms, 2),
        "generation_duration_ms": round(generation_ms, 2),
        "total_duration_ms": round(total_ms, 2),
        "request_id": request_id,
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
    print(f"Request ID: {result.get('request_id', 'unknown')}")
    print(f"Provider: {result.get('provider', 'unknown')}")
    print(f"Model: {result.get('model') or 'Not used'}")
    print(f"Retrieved sources: {result['retrieved_chunks']}")

    print("\n===== PERFORMANCE METRICS =====")
    print(
        f"Retrieval duration: "
        f"{result.get('retrieval_duration_ms', 0.0):.2f} ms"
    )
    print(
        f"Generation duration: "
        f"{result.get('generation_duration_ms', 0.0):.2f} ms"
    )
    print(
        f"Total duration: "
        f"{result.get('total_duration_ms', 0.0):.2f} ms"
    )


if __name__ == "__main__":
    main()
