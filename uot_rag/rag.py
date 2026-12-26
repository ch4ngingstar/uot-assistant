"""The RAG pipeline: question -> retrieve -> (gate) -> prompt -> generate -> cite."""
import re
import time
from typing import Iterator

from .config import settings
from .index import Index
from .llm import LLM, get_llm
from .retriever import Hit, Retriever
from .text import detect_language

NO_ANSWER_TAG = "[NO_ANSWER]"
NO_ANSWER_TEXT = {
    "ar": "لم أجد إجابة لهذا السؤال في وثائق الجامعة المتوفرة لدي. جرّب إعادة صياغة السؤال أو راجع القسم المختص.",
    "en": "I could not find the answer to this question in the university documents I have. "
          "Try rephrasing it or contact the relevant office.",
}

SYSTEM_PROMPT = """You are the official question-answering assistant of the University of Technology (UOT), Baghdad, Iraq.
You answer questions from students and staff using ONLY the numbered context passages taken from university documents.

Rules:
1. Use only facts stated in the context. Never use outside knowledge and never guess numbers, dates, names or rules.
2. After every sentence that uses a passage, cite it with its number in square brackets, e.g. [1] or [2][3].
3. If the context does not contain the answer, reply with exactly {tag} on the first line and nothing else.
4. Answer in {language}, the language of the question, even if the passages are in another language.
5. Be concise and well organised: a direct answer first, then details or a short list when helpful.
6. Each passage says whether it comes from a CURRENT official website or an ARCHIVED (older) one.
   If passages disagree (people in a position, curricula, dates), trust the CURRENT passage.
"""

USER_TEMPLATE = """Context passages:
{context}

Question: {question}

Answer in {language} with citations:"""


def freshness(chunk) -> str:
    """Documents from the old department archive site may be outdated (former
    heads of department, the pre-Bologna curriculum); the main university and
    college websites are current."""
    src = (chunk.meta.get("source") or "") + " " + chunk.doc_id
    if "archive" in src or chunk.doc_id.startswith(("web/", "pdf/")):
        return "ARCHIVED older department website"
    if chunk.doc_id.startswith("uploads/"):
        return "uploaded document"
    return "CURRENT official website"


def build_context(hits: list[Hit], max_chars: int = 6000) -> str:
    parts, used = [], 0
    for n, h in enumerate(hits, start=1):
        c = h.chunk
        where = f", page {c.page}" if c.page else ""
        block = f"[{n}] (source: {c.title}{where} | {freshness(c)})\n{c.text}"
        if used + len(block) > max_chars and parts:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


def source_list(hits: list[Hit]) -> list[dict]:
    out = []
    for n, h in enumerate(hits, start=1):
        c = h.chunk
        out.append({"n": n, "title": c.title, "doc_id": c.doc_id, "page": c.page,
                    "url": c.meta.get("url"), "type": c.meta.get("type"),
                    "score": round(h.score, 4), "text": c.text})
    return out


# Small models sometimes refuse in prose instead of emitting the tag.
REFUSAL_START = re.compile(
    r"^\W*(لا توجد (إجابة|اجابة|معلومات)|لم (أجد|اجد|يتم العثور)|لا تتوفر|لا يوجد في (النصوص|السياق)|"
    r"لا تحتوي (النصوص|المقاطع)|(the )?(provided )?context does not (contain|mention|include)|"
    r"i could not find|there is no information|no information (is )?(available|provided))", re.I)


def is_refusal(answer: str) -> bool:
    # the tag may also appear at the END of a sentence ("...no information. [NO_ANSWER]")
    a = answer.strip()
    return (NO_ANSWER_TAG in a or "NO_ANSWER" in a or a in NO_ANSWER_TEXT.values() or not a
            or bool(REFUSAL_START.match(a)))


TRANSLATE_PROMPT = ("Translate the user's question into {target}. Keep names, course codes and numbers. "
                    "Output only the translated question.")


def translate_query(llm: LLM, question: str, lang: str) -> tuple[str, str]:
    """Translate an Arabic question to English or vice versa (for retrieval only)."""
    target, alt_lang = ("English", "en") if lang == "ar" else ("Arabic", "ar")
    text = "".join(llm.stream(TRANSLATE_PROMPT.format(target=target), question)).strip()
    return text.splitlines()[0].strip() if text else "", alt_lang


class RAG:
    def __init__(self, index: Index | None = None):
        self.index = index or Index()
        self.retriever = Retriever(self.index)
        self._llms: dict[str, LLM] = {}

    def llm(self, provider: str | None = None) -> LLM:
        key = provider or settings.llm_provider
        if key not in self._llms:
            self._llms[key] = get_llm(key)
        return self._llms[key]

    def stream(self, question: str, provider: str | None = None, mode: str | None = None,
               top_k: int | None = None, gate: bool = True) -> Iterator[dict]:
        """Yields events: sources -> token* -> done. Used by the web UI and eval."""
        t0 = time.perf_counter()
        lang = detect_language(question)
        lang_name = "Arabic" if lang == "ar" else "English"
        alt_query = alt_lang = None
        translate_ms = None
        if settings.query_translation and (mode or settings.retrieval_mode) == "hybrid_rerank":
            tt = time.perf_counter()
            alt_query, alt_lang = translate_query(self.llm(provider), question, lang)
            translate_ms = (time.perf_counter() - tt) * 1000
        hits, timings = self.retriever.search(question, mode=mode, top_k=top_k,
                                              alt_query=alt_query or None, alt_lang=alt_lang)
        if translate_ms is not None:
            timings["translate_ms"] = translate_ms
        mode = mode or settings.retrieval_mode

        # Relevance gate: with the cross-encoder we can tell when nothing relevant
        # was found and refuse without calling the LLM (no chance to hallucinate).
        gated = gate and mode == "hybrid_rerank" and (not hits or hits[0].score < settings.min_rerank_score)
        if not hits:
            gated = True
        yield {"type": "sources", "sources": [] if gated else source_list(hits), "lang": lang}

        answer, first_token_ms = "", None
        llm = self.llm(provider)
        if gated:
            answer = NO_ANSWER_TAG
        else:
            system = SYSTEM_PROMPT.format(tag=NO_ANSWER_TAG, language=lang_name)
            user = USER_TEMPLATE.format(context=build_context(hits), question=question, language=lang_name)
            tg = time.perf_counter()
            emitted = 0
            for tok in llm.stream(system, user):
                if first_token_ms is None:
                    first_token_ms = (time.perf_counter() - tg) * 1000
                    # what the user waits: from the question to the first word on screen
                    timings["first_word_ms"] = (time.perf_counter() - t0) * 1000
                answer += tok
                head = answer.lstrip()
                # hold text back while it could still be the refusal tag
                if head.startswith(NO_ANSWER_TAG[: len(head)]) or head.startswith(NO_ANSWER_TAG):
                    continue
                yield {"type": "token", "text": answer[emitted:]}
                emitted = len(answer)
            timings["generate_ms"] = (time.perf_counter() - tg) * 1000

        refused = is_refusal(answer)
        if refused:
            answer = NO_ANSWER_TEXT[lang]
            yield {"type": "token", "text": answer, "replace": True}
        else:
            answer = answer.strip()
        timings["total_ms"] = (time.perf_counter() - t0) * 1000
        if first_token_ms is not None:
            timings["first_token_ms"] = first_token_ms
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)}) if not refused else []
        yield {"type": "done", "answer": answer, "refused": refused, "gated": gated,
               "cited": cited, "timings": {k: round(v, 1) for k, v in timings.items()},
               "model": llm.name, "mode": mode}

    def ask(self, question: str, **kw) -> dict:
        result = {}
        for ev in self.stream(question, **kw):
            if ev["type"] == "sources":
                result["sources"] = ev["sources"]
            elif ev["type"] == "done":
                result.update(ev)
        return result
