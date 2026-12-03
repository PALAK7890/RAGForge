"""Incremental indexing must preserve unrelated documents and vector alignment."""

from pathlib import Path

from knowledge.api.service import RAGService


def test_incremental_index_preserves_old_docs_and_custom_workspace(tmp_path):
    class Embedder:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0] for _ in texts]

    service = RAGService(str(tmp_path / "workspace"))
    service._embedder = Embedder()
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("First document retention is seven years.")
    second.write_text("Second document revenue is four million.")
    service.index_documents(str(first))
    service.index_documents(str(second))
    first.write_text("Updated first document retention is eight years.")
    service.index_documents(str(first))
    chunks, _, vector_store = service._load_search_context()
    assert {Path(c["source_path"]).name for c in chunks} == {"first.txt", "second.txt"}
    assert not any("seven" in c["text"] for c in chunks)
    assert any("eight" in c["text"] for c in chunks)
    assert vector_store.index.ntotal == len(chunks)
    assert (service.index_dir / "manifest.json").exists()


def test_cli_add_shares_service_index_and_preserves_documents(tmp_path, monkeypatch):
    import json
    from typer.testing import CliRunner
    from knowledge.cli import main

    class Embedder:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0] for _ in texts]

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, "embedder", Embedder())
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("Original retention policy.")
    second.write_text("Independent revenue policy.")
    runner = CliRunner()
    assert runner.invoke(main.app, ["add", str(first)]).exit_code == 0
    service = RAGService()
    service._embedder = Embedder()
    service.index_documents(str(second))
    first.write_text("Revised retention policy.")
    assert runner.invoke(main.app, ["add", str(first)]).exit_code == 0
    chunks, _, store = service._load_search_context()
    assert {Path(c["source_path"]).name for c in chunks} == {"first.txt", "second.txt"}
    assert not any("Original" in c["text"] for c in chunks)
    assert any("Revised" in c["text"] for c in chunks)
    assert store.index.ntotal == len(chunks)
    before = json.loads(service.chunks_path.read_text())
    assert runner.invoke(main.app, ["add", str(first)]).exit_code == 0
    assert json.loads(service.chunks_path.read_text()) == before


def test_failed_update_retains_existing_source(tmp_path):
    class Embedder:
        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0] for _ in texts]

    service = RAGService(str(tmp_path / "workspace"))
    service._embedder = Embedder()
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("Original source.")
    service.index_documents(str(first))
    first.write_text("")
    second.write_text("New independent source.")
    service.index_documents(str(first))
    service.index_documents(str(second))
    chunks, _, store = service._load_search_context()
    assert any("Original source." in c["text"] for c in chunks)
    assert any("New independent source." in c["text"] for c in chunks)
    assert store.index.ntotal == len(chunks)
