"use strict";

// ------------------------------------------------------------------ i18n ----
const I18N = {
  en: {
    brand: "UOT Assistant", brandSub: "University of Technology · Iraq", model: "Answer model",
    local: "Local", cloud: "cloud API", retrieval: "Retrieval", m_hr: "Hybrid + re-ranker (best)",
    m_h: "Hybrid (BM25 + vectors)", m_d: "Vectors only (BGE-M3)", m_b: "Keywords only (BM25)",
    topk: "Passages sent to the model", library: "Document library", filter: "Filter documents…",
    upload: "+ Add a document", newChat: "New chat", hello: "Ask about the University of Technology",
    helloSub: "Answers come only from official university documents, with a citation for every claim. Ask in Arabic or English.",
    ask: "Ask a question… / اكتب سؤالك…",
    disclaimer: "Generated answers can contain mistakes. Check the cited source before acting on it.",
    sources: (n) => `${n} source passage${n === 1 ? "" : "s"}`, page: "p.", open: "open",
    translate: "translate", retrieve: "retrieval", rerank: "re-rank", first: "first word", total: "total",
    uploading: "Indexing…", uploaded: (f, n) => `${f}: ${n} passages added.`,
    unavailable: "unavailable", chunks: "passages", docs: "documents",
    groupCurrent: "Current websites", groupArchive: "Archived department site",
    geminiOff: "Gemini is off: add a free API key to .env to compare.", localOff: "Local model is not running (start Ollama).",
  },
  ar: {
    brand: "مساعد الجامعة التكنولوجية", brandSub: "الجامعة التكنولوجية · العراق", model: "نموذج الإجابة",
    local: "محلي", cloud: "سحابي", retrieval: "الاسترجاع", m_hr: "هجين + إعادة ترتيب (الأفضل)",
    m_h: "هجين (BM25 + المتجهات)", m_d: "المتجهات فقط (BGE-M3)", m_b: "الكلمات المفتاحية فقط (BM25)",
    topk: "عدد المقاطع المرسلة للنموذج", library: "مكتبة الوثائق", filter: "ابحث في الوثائق…",
    upload: "+ إضافة وثيقة", newChat: "محادثة جديدة", hello: "اسأل عن الجامعة التكنولوجية",
    helloSub: "الإجابات مأخوذة فقط من وثائق الجامعة الرسمية مع ذكر المصدر لكل معلومة. اسأل بالعربية أو الإنجليزية.",
    ask: "اكتب سؤالك… / Ask a question…",
    disclaimer: "قد تحتوي الإجابات المولّدة على أخطاء. راجع المصدر المذكور قبل الاعتماد عليها.",
    sources: (n) => `المصادر (${n})`, page: "ص", open: "فتح",
    translate: "الترجمة", retrieve: "الاسترجاع", rerank: "إعادة الترتيب", first: "أول كلمة", total: "الإجمالي",
    uploading: "جارٍ الفهرسة…", uploaded: (f, n) => `${f}: أضيف ${n} مقطع.`,
    unavailable: "غير متاح", chunks: "مقطع", docs: "وثيقة",
    groupCurrent: "المواقع الحالية", groupArchive: "موقع القسم المؤرشف",
    geminiOff: "Gemini غير مفعّل: أضف مفتاح API مجانياً في ملف ‎.env للمقارنة.", localOff: "النموذج المحلي غير مشغّل (شغّل Ollama).",
  },
};

const $ = (s, el = document) => el.querySelector(s);
const state = {
  lang: localStore("lang") || "en",
  provider: localStore("provider") || null,
  status: null,
  docs: [],
  busy: false,
};

function localStore(key, value) {
  try {
    if (value === undefined) return localStorage.getItem("uotrag." + key);
    localStorage.setItem("uotrag." + key, value);
  } catch { return null; }
}
const t = (key, ...args) => {
  const v = I18N[state.lang][key] ?? I18N.en[key] ?? key;
  return typeof v === "function" ? v(...args) : v;
};

function applyLang() {
  document.documentElement.lang = state.lang;
  document.documentElement.dir = state.lang === "ar" ? "rtl" : "ltr";
  document.querySelectorAll("[data-i18n]").forEach((el) => (el.textContent = t(el.dataset.i18n)));
  document.querySelectorAll("[data-i18n-ph]").forEach((el) => (el.placeholder = t(el.dataset.i18nPh)));
  $("#langBtn").textContent = state.lang === "ar" ? "English" : "العربية";
  document.title = t("brand");
  renderChips();
  renderIndexInfo();
}

// ------------------------------------------------------------- startup ----
async function init() {
  applyLang();
  try {
    const [status, docs] = await Promise.all([fetch("/api/status").then((r) => r.json()),
                                              fetch("/api/documents").then((r) => r.json())]);
    state.status = status;
    state.docs = docs;
    $("#mode").value = status.default_mode;
    $("#topk").value = status.top_k;
    setupProviders();
    renderDocs();
    renderIndexInfo();
  } catch (e) {
    $("#providerHint").textContent = "Server not reachable.";
    $("#providerHint").classList.add("err");
  }
  try {
    state.suggestions = await fetch("suggestions.json").then((r) => r.json());
    renderChips();
  } catch { /* optional file */ }
}

function setupProviders() {
  const p = state.status.providers;
  $("#ollamaName").textContent = p.ollama.name.replace("ollama:", "");
  const buttons = [...document.querySelectorAll("#providerSeg button")];
  buttons.forEach((b) => {
    const info = p[b.dataset.provider];
    b.disabled = !info.available;
    b.title = info.available ? info.name : info.reason;
    b.onclick = () => selectProvider(b.dataset.provider);
  });
  let chosen = state.provider;
  if (!chosen || !p[chosen]?.available) chosen = p[state.status.default_provider]?.available
    ? state.status.default_provider : Object.keys(p).find((k) => p[k].available);
  selectProvider(chosen);
}

function selectProvider(name) {
  state.provider = name;
  if (name) localStore("provider", name);
  document.querySelectorAll("#providerSeg button").forEach((b) =>
    b.setAttribute("aria-checked", String(b.dataset.provider === name)));
  const p = state.status?.providers;
  const off = p && Object.entries(p).filter(([, x]) => !x.available).map(([k]) => t(k === "gemini" ? "geminiOff" : "localOff"));
  $("#providerHint").textContent = off?.length ? off.join(" · ") : "";
}

function renderIndexInfo() {
  const s = state.status;
  $("#indexInfo").textContent = s ? `${s.index.documents ?? state.docs.length} ${t("docs")} · ${s.chunks} ${t("chunks")}` : "";
}

function renderDocs() {
  const q = $("#docFilter").value.trim().toLowerCase();
  const list = $("#docList");
  list.replaceChildren();
  const shown = state.docs.filter((d) => !q || d.title.toLowerCase().includes(q));
  let group = null;
  for (const d of shown) {
    if (d.current !== group) {
      group = d.current;
      const h = document.createElement("li");
      h.className = "docs-group";
      h.textContent = t(d.current ? "groupCurrent" : "groupArchive");
      list.append(h);
    }
    const li = document.createElement("li");
    const tag = document.createElement("span");
    tag.className = "tag " + (d.type || "");
    tag.textContent = d.type === "web" ? "web" : (d.type || "doc");
    const a = document.createElement("a");
    a.textContent = d.title;
    a.dir = "auto";
    a.href = d.type === "web" && d.url ? d.url : `/files/${encodeURI(d.doc_id)}`;
    a.target = "_blank";
    a.rel = "noopener";
    li.append(tag, a);
    list.append(li);
  }
  $("#docCount").textContent = shown.length;
}

function renderChips() {
  const box = $("#chips");
  if (!box) return;
  box.replaceChildren();
  const list = state.suggestions?.[state.lang] || [];
  for (const q of list) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.dir = "auto";
    b.textContent = q;
    b.onclick = () => ask(q);
    box.append(b);
  }
}

// ----------------------------------------------------------- rendering ----
function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

/** Minimal, safe markdown: paragraphs, bullet / numbered lists, **bold**, [n] citations. */
function renderMarkdown(text) {
  const lines = escapeHtml(text.trim()).split("\n");
  let html = "", list = null;
  const inline = (s) => s
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\[(\d{1,2})\]/g, '<button type="button" class="cite" data-n="$1">$1</button>');
  const close = () => { if (list) { html += `</${list}>`; list = null; } };
  for (const raw of lines) {
    const line = raw.trim();
    const ul = line.match(/^[-*•]\s+(.*)/), ol = line.match(/^\d+[.)]\s+(.*)/);
    if (ul || ol) {
      const kind = ul ? "ul" : "ol";
      if (list !== kind) { close(); html += `<${kind}>`; list = kind; }
      html += `<li>${inline((ul || ol)[1])}</li>`;
    } else if (!line) {
      close();
    } else {
      close();
      html += `<p>${inline(line.replace(/^#+\s*/, ""))}</p>`;
    }
  }
  close();
  return html;
}

// ⁦ ... ⁩ isolates the value so "75 ms" keeps its order inside Arabic text
function fmtMs(ms) { return "⁦" + (ms >= 1000 ? (ms / 1000).toFixed(1) + " s" : Math.round(ms) + " ms") + "⁩"; }

function renderSources(msg, sources) {
  const det = $(".sources", msg);
  if (!sources.length) return;
  det.hidden = false;
  $("summary", det).textContent = t("sources", sources.length);
  const ol = $("ol", det);
  for (const s of sources) {
    const li = document.createElement("li");
    li.className = "src";
    li.dataset.n = s.n;
    // PDFs open from the local copy at the cited page; web pages open their original URL
    const local = `/files/${encodeURI(s.doc_id)}${s.page ? "#page=" + s.page : ""}`;
    const href = s.type === "web" && s.url ? s.url : local;
    li.innerHTML = `<div class="src-head"><span class="src-n">[${s.n}]</span>
      <span class="src-title" dir="auto"><a target="_blank" rel="noopener"></a></span>
      <span class="src-score"></span></div><div class="src-text" dir="auto"></div>`;
    const a = $("a", li);
    a.href = href;
    a.textContent = s.title + (s.page ? ` · ${t("page")} ${s.page}` : "");
    $(".src-score", li).textContent = s.score.toFixed(3);
    const body = $(".src-text", li);
    body.textContent = s.text;
    body.onclick = () => body.classList.toggle("open");
    ol.append(li);
  }
}

function renderMeta(msg, done) {
  const meta = $(".meta", msg);
  const tm = done.timings || {};
  const pills = [[done.model, "model"]];
  if (tm.translate_ms != null) pills.push([`${t("translate")} ${fmtMs(tm.translate_ms)}`]);
  if (tm.retrieve_ms != null) pills.push([`${t("retrieve")} ${fmtMs(tm.retrieve_ms)}`]);
  if (tm.rerank_ms != null) pills.push([`${t("rerank")} ${fmtMs(tm.rerank_ms)}`]);
  if (tm.first_word_ms != null) pills.push([`${t("first")} ${fmtMs(tm.first_word_ms)}`]);
  if (tm.total_ms != null) pills.push([`${t("total")} ${fmtMs(tm.total_ms)}`]);
  for (const [text, cls] of pills) {
    const s = document.createElement("span");
    s.className = "pill" + (cls ? " " + cls : "");
    s.textContent = text;
    meta.append(s);
  }
}

// --------------------------------------------------------------- asking ----
async function ask(question) {
  question = question.trim();
  if (!question || state.busy) return;
  state.busy = true;
  $("#send").disabled = true;
  $("#empty")?.remove();

  const thread = $("#thread");
  const user = document.createElement("div");
  user.className = "msg user";
  user.innerHTML = '<div class="bubble" dir="auto"></div>';
  $(".bubble", user).textContent = question;
  const msg = $("#tplAnswer").content.firstElementChild.cloneNode(true);
  thread.append(user, msg);
  msg.scrollIntoView({ block: "end" });

  const answerEl = $(".answer", msg);
  let text = "", started = false;
  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, provider: state.provider, mode: $("#mode").value,
                             top_k: Number($("#topk").value) || undefined }),
    });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) !== -1) {
        const line = buf.slice(0, i).replace(/^data: /, "");
        buf = buf.slice(i + 2);
        if (!line) continue;
        const ev = JSON.parse(line);
        if (ev.type === "sources") renderSources(msg, ev.sources);
        else if (ev.type === "token") {
          text = ev.replace ? ev.text : text + ev.text;
          if (!started) { started = true; }
          answerEl.innerHTML = renderMarkdown(text);
        } else if (ev.type === "done") {
          answerEl.innerHTML = renderMarkdown(ev.answer);
          if (ev.refused) { answerEl.classList.add("refused"); $(".sources", msg).hidden = true; }
          renderMeta(msg, ev);
        } else if (ev.type === "error") throw new Error(ev.message);
      }
      thread.scrollTop = thread.scrollHeight;
    }
  } catch (e) {
    answerEl.innerHTML = `<p class="error"></p>`;
    $(".error", answerEl).textContent = "⚠ " + e.message;
  } finally {
    state.busy = false;
    $("#send").disabled = false;
    thread.scrollTop = thread.scrollHeight;
  }
}

// -------------------------------------------------------------- events ----
$("#form").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("#q").value;
  $("#q").value = "";
  autosize();
  ask(q);
});
$("#q").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("#form").requestSubmit(); }
});
function autosize() { const q = $("#q"); q.style.height = "auto"; q.style.height = Math.min(q.scrollHeight, 180) + "px"; }
$("#q").addEventListener("input", autosize);

// clicking a citation highlights its source card
$("#thread").addEventListener("click", (e) => {
  const c = e.target.closest(".cite");
  if (!c) return;
  const msg = c.closest(".msg");
  const det = $(".sources", msg);
  det.open = true;
  const card = det.querySelector(`.src[data-n="${c.dataset.n}"]`);
  if (!card) return;
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  card.classList.add("flash");
  setTimeout(() => card.classList.remove("flash"), 1600);
});

$("#docFilter").addEventListener("input", renderDocs);
$("#langBtn").onclick = () => { state.lang = state.lang === "ar" ? "en" : "ar"; localStore("lang", state.lang); applyLang(); };
$("#menuBtn").onclick = () => $("#side").classList.toggle("open");
$("#newChat").onclick = () => location.reload();

$("#upload").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const msg = $("#uploadMsg");
  msg.classList.remove("err");
  msg.textContent = t("uploading");
  const fd = new FormData();
  fd.append("file", file);
  try {
    const r = await fetch("/api/upload", { method: "POST", body: fd });
    const j = await r.json();
    if (!r.ok) throw new Error(j.detail || r.statusText);
    msg.textContent = t("uploaded", j.file, j.chunks_added);
    state.docs = await fetch("/api/documents").then((x) => x.json());
    state.status = await fetch("/api/status").then((x) => x.json());
    renderDocs();
    renderIndexInfo();
  } catch (err) {
    msg.textContent = err.message;
    msg.classList.add("err");
  }
  e.target.value = "";
});

init();
