
from hci.documents.chunking import chunk_document


def make_document(pages):
    return {
        "document_id": "sample_policy",
        "filename": "sample_policy.pdf",
        "source_path": "data/raw/sample_policy.pdf",
        "pages": pages,
    }


def test_document_is_split_into_chunks():
    document = make_document([
        {"page": 1, "text": "A " * 1500}
    ])

    chunks = chunk_document(
        document,
        chunk_size=500,
        overlap=50,
    )

    assert len(chunks) > 1
    assert all(len(chunk["text"]) <= 500 for chunk in chunks)


def test_page_provenance_is_preserved():
    document = make_document([
        {"page": 1, "text": "Prior authorization is required."},
        {"page": 2, "text": "Duplicate claims may be denied."},
    ])

    chunks = chunk_document(document)

    assert chunks[0]["page"] == 1
    assert chunks[1]["page"] == 2
    assert chunks[0]["filename"] == "sample_policy.pdf"


def test_empty_pages_are_skipped():
    document = make_document([
        {"page": 1, "text": ""},
        {"page": 2, "text": "Valid policy text."},
    ])

    chunks = chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0]["page"] == 2


def test_chunk_ids_are_stable():
    document = make_document([
        {"page": 1, "text": "Prior authorization is required."}
    ])

    first = chunk_document(document)
    second = chunk_document(document)

    assert first[0]["chunk_id"] == second[0]["chunk_id"]


def test_invalid_chunk_parameters_are_rejected():
    document = make_document([
        {"page": 1, "text": "Example policy text."}
    ])

    try:
        chunk_document(document, chunk_size=100, overlap=100)
        assert False, "Expected ValueError"
    except ValueError:
        pass
