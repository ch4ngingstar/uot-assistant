"""Unit tests for the model-free parts of the pipeline.  Run: uv run pytest -q"""
from eval.metrics import binary_prf, fact_recall, retrieval_metrics, token_f1
from uot_rag.chunking import _pack, _split, chunk_pages
from uot_rag.index import BM25
from uot_rag.ingest import Page
from uot_rag.text import clean_text, detect_language, normalize_for_search, tokenize


# ---------------------------------------------------------------- text --------
def test_presentation_forms_are_repaired():
    # "ﺍﻟﺠﺎﻣﻌﺔ" written with Arabic presentation-form glyphs, as many PDFs store it
    assert clean_text("ﺍﻟﺠﺎﻣﻌﺔ") == "الجامعة"


def test_search_normalisation_unifies_spelling_variants():
    assert normalize_for_search("إمتحان") == normalize_for_search("امتحان")
    assert normalize_for_search("الجامعة") == normalize_for_search("الجامعه")
    assert normalize_for_search("مُدَرِّس") == normalize_for_search("مدرس")
    assert normalize_for_search("٢٠٢٤") == "2024"


def test_tokenize_strips_prefixes_and_stopwords():
    toks = tokenize("والطلاب في الجامعة")
    assert "في" not in toks
    assert "طلاب" in toks and "جامع" in toks


def test_language_detection():
    assert detect_language("ما هي شروط القبول؟") == "ar"
    assert detect_language("What are the admission requirements?") == "en"


# ------------------------------------------------------------ chunking --------
def test_split_respects_size():
    text = ("Sentence number one is here. " * 80).strip()
    assert all(len(p) <= 200 for p in _split(text, 200))


def test_pack_overlap_carries_context():
    pieces = [f"word{i} " * 10 for i in range(10)]
    chunks = _pack(pieces, 150, 40)
    assert len(chunks) > 1
    # the start of each chunk repeats text from the end of the previous one
    assert chunks[1].split()[0] in chunks[0]


def test_chunk_pages_dedupes_and_keeps_page_numbers():
    body = "Admission requires a bachelor degree with an average of at least 65 percent. " * 3
    pages = [Page("a.pdf", "Guide", body, page=2), Page("b.md", "Copy", body)]
    chunks = chunk_pages(pages, size=900, overlap=100)
    assert len(chunks) == 1 and chunks[0].page == 2


# ---------------------------------------------------------------- bm25 --------
def test_bm25_ranks_matching_document_first():
    docs = [tokenize(t) for t in ["computer networks syllabus", "شروط القبول في الدراسات العليا", "library books"]]
    bm = BM25(docs)
    assert bm.scores(tokenize("ما شروط القبول")).argmax() == 1
    assert bm.scores(tokenize("networks")).argmax() == 0


# ------------------------------------------------------------- metrics --------
def test_retrieval_metrics():
    m = retrieval_metrics(["x", "gold", "y", "gold"], {"gold"}, k=3)
    assert m["hit@3"] == 1.0 and m["mrr"] == 0.5
    assert abs(m["precision@3"] - 1 / 3) < 1e-9
    assert retrieval_metrics(["x"], {"gold"}, k=1)["hit@1"] == 0.0


def test_answer_metrics():
    assert token_f1("The minimum average is 65 [1].", "minimum average 65") > 0.8
    assert fact_recall("يجب أن يكون المعدل 65% على الأقل", ["65%"]) == 1.0
    assert fact_recall("no numbers here", ["65%", "45 years"]) == 0.0


def test_binary_prf():
    r = binary_prf([1, 1, 0, 0], [1, 0, 1, 0])
    assert r["precision"] == 0.5 and r["recall"] == 0.5 and r["accuracy"] == 0.5
