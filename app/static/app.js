// StudyRAG frontend: plain JS, no build step.
const $ = (s) => document.querySelector(s);
const state = { sessionId: null, docs: [], selected: new Set(), config: null };

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(errorText(body.detail) || `Request failed (${res.status})`);
  return body;
}
// FastAPI validation errors (422) send detail as a list of objects, not a string.
function errorText(detail) {
  if (!detail) return "";
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return detail.map((d) => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`).join("; ");
  return JSON.stringify(detail);
}
const postJSON = (path, data) =>
  api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
// Tiny markdown: **bold**, `code`, keep line breaks (pre-wrap).
function md(s) {
  return esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/`([^`]+)`/g, "<code>$1</code>");
}
const opts = () => ({
  doc_ids: state.selected.size ? [...state.selected] : null,
  backend: $("#backend").value || null,
  top_k: Number($("#topk").value) || null,
});

// ---------- tabs ----------
document.querySelectorAll(".tabs button").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll(".tabs button, .tab").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    $(`#tab-${b.dataset.tab}`).classList.add("active");
  })
);

// ---------- config ----------
async function loadConfig() {
  state.config = await api("/api/config");
  $("#backend").innerHTML = state.config.backends
    .map((b) => `<option value="${b}" ${b === state.config.default_backend ? "selected" : ""}>${b}</option>`)
    .join("");
  $("#topk").value = state.config.top_k;
}

// ---------- documents ----------
async function loadDocs() {
  const { documents } = await api("/api/documents");
  state.docs = documents;
  $("#docs").innerHTML = documents.length
    ? documents.map((d) => `
      <li>
        <input type="checkbox" data-id="${d.id}" ${state.selected.has(d.id) ? "checked" : ""}/>
        <span title="${esc(d.filename)} · ${d.pages} pages · ${d.chunks} chunks">
          <a href="/api/documents/${d.id}/file" target="_blank">${esc(d.filename)}</a>
        </span>
        <button title="Delete" data-del="${d.id}">✕</button>
      </li>`).join("")
    : `<li class="muted">No PDFs yet</li>`;
}
$("#docs").addEventListener("change", (e) => {
  const id = e.target.dataset.id;
  if (!id) return;
  e.target.checked ? state.selected.add(id) : state.selected.delete(id);
});
$("#docs").addEventListener("click", async (e) => {
  const id = e.target.dataset.del;
  if (!id || !confirm("Delete this document and its index?")) return;
  await api(`/api/documents/${id}`, { method: "DELETE" });
  state.selected.delete(id);
  loadDocs();
});

async function upload(files) {
  if (!files.length) return;
  const fd = new FormData();
  [...files].forEach((f) => fd.append("files", f));
  $("#uploadStatus").textContent = `Indexing ${files.length} file(s)… (first upload loads the embedding model)`;
  try {
    const { documents } = await api("/api/documents", { method: "POST", body: fd });
    $("#uploadStatus").textContent = documents
      .map((d) => `✓ ${d.filename}: ${d.pages} pages → ${d.chunks} chunks (${(d.total_ms / 1000).toFixed(1)}s)`)
      .join("\n");
    loadDocs();
  } catch (err) {
    $("#uploadStatus").innerHTML = `<span class="error">${esc(err.message)}</span>`;
  }
}
$("#file").addEventListener("change", (e) => upload(e.target.files));
const drop = $("#drop");
["dragover", "dragenter"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("over")));
drop.addEventListener("drop", (e) => { e.preventDefault(); upload(e.dataTransfer.files); });

// ---------- sessions ----------
async function loadSessions() {
  const { sessions } = await api("/api/sessions");
  $("#sessions").innerHTML = sessions
    .map((s) => `<li data-id="${s.id}" class="${s.id === state.sessionId ? "active" : ""}">${esc(s.title)}</li>`)
    .join("");
}
$("#sessions").addEventListener("click", async (e) => {
  const id = e.target.dataset.id;
  if (!id) return;
  state.sessionId = id;
  const { messages } = await api(`/api/sessions/${id}/messages`);
  $("#messages").innerHTML = "";
  messages.forEach((m) => addMessage(m.role, m.content, m.sources));
  loadSessions();
});
$("#newChat").addEventListener("click", () => {
  state.sessionId = null;
  $("#messages").innerHTML = `<div class="empty">New chat. Ask anything about your notes.</div>`;
  loadSessions();
});

// ---------- chat ----------
function sourceChips(sources) {
  if (!sources?.length) return "";
  return `<div class="sources">${sources
    .map((s) => `<a class="chip" target="_blank" href="/api/documents/${s.doc_id}/file#page=${s.page}"
      title="${esc(s.snippet)}">${esc(s.source)} · p.${s.page}</a>`).join("")}</div>`;
}
function addMessage(role, text, sources, meta) {
  $(".empty")?.remove();
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.innerHTML = md(text) + (role === "assistant" ? sourceChips(sources) : "") + (meta ? `<div class="meta">${esc(meta)}</div>` : "");
  $("#messages").appendChild(div);
  $("#messages").scrollTop = $("#messages").scrollHeight;
  return div;
}
$("#chatForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("#question").value.trim();
  if (!q) return;
  $("#question").value = "";
  addMessage("user", q);
  const thinking = addMessage("assistant", "Searching your notes…");
  thinking.classList.add("thinking");
  const btn = e.submitter || e.currentTarget.querySelector("button[type=submit]"); btn.disabled = true;
  try {
    const r = await postJSON("/api/chat", { question: q, session_id: state.sessionId, ...opts() });
    thinking.remove();
    const rewritten = r.standalone_question !== q ? ` · searched: "${r.standalone_question}"` : "";
    addMessage("assistant", r.answer, r.sources, `${r.backend} · retrieval ${r.retrieval_ms} ms${rewritten}`);
    if (state.sessionId !== r.session_id) { state.sessionId = r.session_id; loadSessions(); }
  } catch (err) {
    thinking.classList.remove("thinking");
    thinking.innerHTML = `<span class="error">${esc(err.message)}</span>`;
  } finally { btn.disabled = false; }
});
$("#question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#chatForm").requestSubmit(); }
});

// ---------- quiz ----------
$("#quizForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = e.submitter || e.currentTarget.querySelector("button[type=submit]"); btn.disabled = true;
  $("#quiz").innerHTML = `<p class="muted">Writing questions from your notes…</p>`;
  try {
    const quiz = await postJSON("/api/quiz", { topic: $("#quizTopic").value || null, n: Number($("#quizN").value), ...opts() });
    let answered = 0, correct = 0;
    $("#quiz").innerHTML = `<h3>${esc(quiz.title)}</h3><div class="score" id="score"></div>` + quiz.questions.map((q, i) => `
      <div class="q" data-i="${i}">
        <h4>${i + 1}. ${esc(q.question)}</h4>
        ${q.options.map((o, j) => `<button class="opt" data-j="${j}">${"ABCD"[j]}. ${esc(o)}</button>`).join("")}
        <div class="explain">${esc(q.explanation)}${q.page ? ` <i>(${esc(q.source || "")} p.${q.page})</i>` : ""}</div>
      </div>`).join("");
    $("#quiz").querySelectorAll(".q").forEach((el) => {
      const q = quiz.questions[el.dataset.i];
      el.addEventListener("click", (ev) => {
        const j = ev.target.dataset.j;
        if (j === undefined || el.dataset.done) return;
        el.dataset.done = 1; answered++;
        if (Number(j) === q.answer_index) correct++; else ev.target.classList.add("wrong");
        el.querySelectorAll(".opt")[q.answer_index].classList.add("correct");
        el.querySelector(".explain").style.display = "block";
        $("#score").textContent = `Score: ${correct} / ${answered}` + (answered === quiz.questions.length ? " 🎉 done" : "");
      });
    });
  } catch (err) {
    $("#quiz").innerHTML = `<p class="error">${esc(err.message)}</p>`;
  } finally { btn.disabled = false; }
});

// ---------- flashcards ----------
$("#cardsForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = e.submitter || e.currentTarget.querySelector("button[type=submit]"); btn.disabled = true;
  $("#cards").innerHTML = `<p class="muted">Making flashcards…</p>`;
  try {
    const deck = await postJSON("/api/flashcards", { topic: $("#cardsTopic").value || null, n: Number($("#cardsN").value), ...opts() });
    $("#cards").innerHTML = deck.cards.map((c) => `
      <div class="card"><div class="card-inner">
        <div class="face">${esc(c.front)}<small>tap to flip</small></div>
        <div class="face back">${esc(c.back)}${c.page ? `<small>${esc(c.source || "")} p.${c.page}</small>` : ""}</div>
      </div></div>`).join("");
    $("#cards").querySelectorAll(".card").forEach((c) => c.addEventListener("click", () => c.classList.toggle("flipped")));
  } catch (err) {
    $("#cards").innerHTML = `<p class="error">${esc(err.message)}</p>`;
  } finally { btn.disabled = false; }
});

// ---------- compare Chroma vs FAISS ----------
$("#compareForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("#compareQ").value.trim();
  const o = opts();
  const cols = await Promise.all(state.config.backends.map((b) =>
    postJSON("/api/search", { query: q, backend: b, doc_ids: o.doc_ids, top_k: o.top_k }).catch((err) => ({ backend: b, error: err.message }))
  ));
  $("#compare").innerHTML = cols.map((c) => `
    <div><h4>${c.backend}${c.retrieval_ms !== undefined ? ` · ${c.retrieval_ms} ms` : ""}</h4>
    ${c.error ? `<p class="error">${esc(c.error)}</p>` : c.results.map((r, i) => `
      <div class="hit"><b>#${i + 1}</b> ${esc(r.source)} p.${r.page} · score ${r.score}<br/>${esc(r.text.slice(0, 260))}…</div>`).join("")}
    </div>`).join("");
});

loadConfig().then(() => Promise.all([loadDocs(), loadSessions()]));
