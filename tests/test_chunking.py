from src.ingest.chunking import chunk_document
from src.ingest.loaders import Document

DOC = """# My Runbook

## Purpose
Restart things safely.

---

## Steps
1. First step:
   `cmd-one --flag`
2. Second step:
   `cmd-two`
3. Third step.
"""


def test_sections_and_title_are_tracked():
    chunks = chunk_document(Document("runbooks/x.md", DOC, {"doc_type": "runbook"}), 200, 20)
    assert [c.section for c in chunks] == ["Purpose", "Steps"]
    assert all(c.title == "My Runbook" for c in chunks)
    assert chunks[1].indexed_text.startswith("My Runbook > Steps")
    assert "---" not in chunks[0].text


def test_small_section_kept_whole_so_procedures_are_not_split():
    steps = chunk_document(Document("x.md", DOC), 200, 20)[1]
    assert "cmd-one --flag" in steps.text and "Third step" in steps.text


def test_long_section_split_on_item_boundaries_with_overlap():
    chunks = chunk_document(Document("x.md", DOC), max_words=8, overlap_words=6)
    step_chunks = [c for c in chunks if c.section == "Steps"]
    assert len(step_chunks) > 1
    # every list item stays together with its continuation line (command)
    assert any("1. First step:\n   `cmd-one --flag`" in c.text for c in step_chunks)
    # chunk ids are unique
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_real_corpus_chunks(chunks):
    restart = [c for c in chunks if c.doc_id == "runbooks/service-x-restart.md" and c.section == "Restart Steps"]
    assert len(restart) == 1, "the 9-step restart procedure should stay in one chunk"
    assert "systemctl start service-x" in restart[0].text
