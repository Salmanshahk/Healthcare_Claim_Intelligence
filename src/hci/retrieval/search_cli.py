
import argparse

from hci.retrieval.search import PolicyRetriever


def main():
    parser = argparse.ArgumentParser(
        description="Search healthcare policy documents."
    )

    parser.add_argument(
        "query",
        type=str,
        help="Natural-language policy question.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    retriever = PolicyRetriever()
    results = retriever.search(
        args.query,
        top_k=args.top_k,
    )

    print("\n===== POLICY SEARCH RESULTS =====")

    if not results:
        print("No matching policy sections found.")
        return

    for rank, result in enumerate(results, start=1):
        print(f"\nResult {rank}")
        print(f"Similarity: {result['score']:.4f}")
        print(f"Document: {result.get('filename')}")
        print(f"Page: {result.get('page')}")
        print(f"Chunk ID: {result.get('chunk_id')}")
        print(f"Text:\n{result.get('text')}")


if __name__ == "__main__":
    main()
