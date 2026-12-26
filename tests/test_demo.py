from demo import benchmark, search


def test_bilingual_demo():
    assert search("متى تبدأ العطلة الربيعية؟").doc_id.endswith("break.md")
    assert search("When do resit exams start?").doc_id.endswith("resits.md")
    assert search("xylophone") is None


def test_retrieval_tables_agree():
    assert [(name, hits, n) for name, hits, n, _ in benchmark()][-1] == (
        "hybrid_rerank_translate", 66, 71
    )
