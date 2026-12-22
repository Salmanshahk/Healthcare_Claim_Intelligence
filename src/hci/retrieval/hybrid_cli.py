
import argparse

from hci.retrieval.hybrid_search import HybridPolicyRetriever


def main():
    parser = argparse.ArgumentParser(
        description="Hybrid healthcare policy search."
    )

    parser.add_argument(
        "query",
        help="Natural-language policy question.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=6,
    )

    args = parser.parse_args()

    if args.top_k < 1 or args.candidate_k < 1:
        parser.error("top-k and candidate-k must be positive.")

    retriever = HybridPolicyRetriever()

    results = retriever.search(
        args.query,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
    )

    print("\n===== HYBRID POLICY SEARCH =====")

    if not results:
        print("No relevant policy sections found.")
        return

    for rank, result in enumerate(results, start=1):
        print(f"\nResult {rank}")
        print(f"RRF score: {result['rrf_score']:.6f}")
        print(f"Semantic rank: {result['semantic_rank']}")
        print(f"Keyword rank: {result['keyword_rank']}")
        print(f"Document: {result.get('filename')}")
        print(f"Page: {result.get('page')}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Text:\n{result['text']}")


if __name__ == "__main__":
    main()
