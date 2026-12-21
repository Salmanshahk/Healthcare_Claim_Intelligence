
import json

from hci.documents.pipeline import process_document


def test_pipeline_creates_extraction_and_chunks(tmp_path):
    source = tmp_path / "policy.txt"
    source.write_text(
        "Prior authorization is required.\n\n"
        "Duplicate claims may be denied.",
        encoding="utf-8",
    )

    output_dir = tmp_path / "processed"

    result = process_document(
        input_path=source,
        output_dir=output_dir,
        chunk_size=100,
        overlap=10,
    )

    assert result["document_id"] == "policy"
    assert result["page_count"] == 1
    assert result["chunk_count"] >= 1

    extraction_path = output_dir / "policy.json"
    chunks_path = output_dir / "policy.chunks.jsonl"

    assert extraction_path.exists()
    assert chunks_path.exists()

    with chunks_path.open(encoding="utf-8") as file:
        chunks = [json.loads(line) for line in file]

    assert chunks
    assert all(chunk["document_id"] == "policy" for chunk in chunks)
    assert all(chunk["page"] == 1 for chunk in chunks)
