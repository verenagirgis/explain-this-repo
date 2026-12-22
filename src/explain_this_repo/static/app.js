"use strict";
// Repo text and model text are untrusted, so everything is built from DOM nodes and textContent, never HTML strings.

const $ = (id) => document.getElementById(id);
const EXAMPLES = ["pallets/flask", "gin-gonic/gin", "honojs/hono"];
let repo = null;      // {id, owner, name, commit}
let history = [];     // [{question, answer}]
let canAsk = false;
let session = 0;      // goes up on every load, so late replies for the previous repo are ignored

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((c) => c !== null && c !== ""));
  return node;
}

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").className = isError ? "error" : "";
}

async function post(path, body) {
  let response;
  try {
    response = await fetch(path, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
  } catch {
    throw new Error("The local server isn't responding. Is `explain-repo serve` still running?");
  }
  if (!response.ok) {
    const { detail } = await response.json().catch(() => ({}));
    throw new Error(typeof detail === "string" ? detail : "The request wasn't valid.");
  }
  return response;
}

// The server sends one JSON object per line: progress events, then a result or an error.
async function stream(path, body, onEvent) {
  const reader = (await post(path, body)).body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) throw new Error("The connection closed before the result arrived. Try again.");
    buffer += value;
    const lines = buffer.split("\n");
    buffer = lines.pop();
    for (const line of lines) {
      const event = JSON.parse(line);
      if (event.type === "result") return event.data;
      if (event.type === "error") throw new Error(event.message);
      onEvent(event);
    }
  }
}

// --- citations and text ---------------------------------------------------------------------------------------

function citeButton(path, start, end, url) {
  const label = start === end ? `${path}:${start}` : `${path}:${start}-${end}`;
  return el("button", { type: "button", className: "cite", textContent: label, onclick: () => openSource(path, start, end, url) });
}

async function openSource(path, start, end, url) {
  $("source-title").textContent = `${path}, lines ${start} to ${end}`;
  $("source-link").href = url;
  $("source-code").replaceChildren("Loading");
  $("source").showModal();
  try {
    const data = await (await post("/api/lines", { repo: repo.id, path, start, end })).json();
    $("source-code").replaceChildren(...data.lines.map((text, i) => {
      const n = data.first + i;
      const row = el("span", { className: n >= start && n <= end ? "row cited" : "row", textContent: text || " " });
      row.dataset.n = n;
      return row;
    }));
    $("source-code").querySelector(".cited")?.scrollIntoView({ block: "center" });
  } catch (error) {
    $("source-code").replaceChildren(error.message);
  }
}

// Inline Markdown: `code`, **bold** and citations that the server has checked.
function inline(text, citations) {
  const out = [];
  let rest = text;
  while (rest) {
    let best = null;
    for (const [key, c] of citations) {
      const at = rest.indexOf(key);
      if (at >= 0 && (!best || at < best.at)) {
        best = { at, length: key.length, node: () => citeButton(c.path, c.start, c.end, c.url) };
      }
    }
    for (const [pattern, tag] of [[/`([^`]+)`/, "code"], [/\*\*(.+?)\*\*/, "strong"]]) {
      const m = pattern.exec(rest);
      if (m && (!best || m.index < best.at)) {
        best = {
          at: m.index, length: m[0].length,
          node: () => (tag === "code" ? el("code", { textContent: m[1] }) : el("strong", {}, ...inline(m[1], citations))),
        };
      }
    }
    if (!best) { out.push(rest); break; }
    if (best.at) out.push(rest.slice(0, best.at));
    out.push(best.node());
    rest = rest.slice(best.at + best.length);
  }
  return out;
}

function renderMarkdown(text, citationList) {
  const citations = new Map(citationList.map((c) => [`[${c.path}:${c.start}-${c.end}]`, c]));
  const root = el("div", { className: "answer" });
  let list = null, paragraph = null, code = null;
  for (const line of text.split("\n")) {
    if (/^\s*```/.test(line)) {
      if (code) code = null;
      else { code = el("code"); root.append(el("pre", {}, code)); }
      list = paragraph = null;
      continue;
    }
    if (code) { code.append(line + "\n"); continue; }
    const item = /^\s*(?:([-*])|\d+[.)])\s+(.*)$/.exec(line);
    if (item) {
      const tag = item[1] ? "ul" : "ol";
      if (!list || (list.localName !== tag && !/^\s/.test(line))) { list = el(tag); root.append(list); }
      list.append(el("li", {}, ...inline(item[2], citations)));
      paragraph = null;
    } else if (!line.trim()) {
      paragraph = null;
    } else if (list && /^\s+/.test(line)) {
      list.lastChild.append(" ", ...inline(line.trim(), citations));
    } else {
      if (!paragraph) { paragraph = el("p"); root.append(paragraph); list = null; } else paragraph.append(" ");
      paragraph.append(...inline(line.replace(/^#+\s*/, "").trim(), citations));
    }
  }
  return root;
}

// --- map ------------------------------------------------------------------------------------------------------

async function drawDiagram(source) {
  const box = el("div", { className: "diagram" });
  try {
    const dark = matchMedia("(prefers-color-scheme: dark)").matches;
    mermaid.initialize({ startOnLoad: false, securityLevel: "strict", theme: dark ? "dark" : "neutral",
      flowchart: { htmlLabels: false } });
    const { svg } = await mermaid.render(`diagram-${session}`, source);
    const parsed = new DOMParser().parseFromString(svg, "image/svg+xml").documentElement;
    if (parsed.localName !== "svg") throw new Error("not SVG");
    parsed.setAttribute("role", "img");
    parsed.setAttribute("aria-label", "Architecture diagram. The connections are listed below it.");
    box.append(document.importNode(parsed, true));
  } catch {
    box.append(el("p", { className: "note", textContent: "The diagram couldn't be drawn. Its source is below." }));
  }
  return box;
}

function section(title, ...content) {
  return [el("h3", { textContent: title }), ...content];
}

async function renderMap(map) {
  const parts = [];
  if (map.purpose) parts.push(el("p", { textContent: map.purpose }));
  if (map.note) parts.push(el("p", { className: "note", textContent: map.note }));
  parts.push(...section("Architecture", await drawDiagram(map.diagram)));
  if (map.edges.length) {
    parts.push(el("details", {}, el("summary", { textContent:
      `What the ${map.edges.length} arrows are based on${map.hidden_edges ? ` (${map.hidden_edges} weaker links not drawn)` : ""}` }),
      el("ul", {}, ...map.edges.map((e) => el("li", {}, `${e.from} uses ${e.to}, for example `, el("code", { textContent: e.example }))))));
  }
  parts.push(el("details", {}, el("summary", { textContent: "Mermaid source" }), el("pre", { textContent: map.diagram })));
  parts.push(...section("Components", el("dl", {}, ...map.components.flatMap((c) => [
    el("dt", { textContent: c.name }),
    el("dd", {}, c.description, el("div", { className: "paths", textContent: c.paths.join("  ") })),
  ]))));
  const located = (item, text) => el("li", {}, text, " ", citeButton(item.path, item.start, item.end, item.url));
  if (map.entry_points.length) {
    parts.push(...section("Entry points", el("ul", {}, ...map.entry_points.map((e) => located(e, `${e.name}: ${e.description}`)))));
  }
  if (map.data_flow.length) {
    parts.push(...section("Data flow", el("ol", {}, ...map.data_flow.map((s) => located(s, s.step)))));
  }
  if (map.dependencies.length) {
    parts.push(...section("Key dependencies", el("ul", {}, ...map.dependencies.map((d) =>
      el("li", {}, el("code", { textContent: d.name }), `: ${d.used_for}`)))));
  }
  if (map.source === "model") {
    const cost = map.cached ? "reused from an earlier run" : `$${map.cost_usd.toFixed(3)}, ${map.seconds} s`;
    parts.push(el("p", { className: "note", textContent: `Written by ${map.model} (${cost}). Arrows come from the code, not the model.` }));
  }
  return parts;
}

function facts(info) {
  const c = info.counts, t = info.timings;
  const skipped = Object.values(info.skipped).reduce((a, b) => a + b, 0);
  const seconds = Object.values(t).reduce((a, b) => a + b, 0).toFixed(1);
  return [
    `${c.files.toLocaleString()} files, ${c.chunks.toLocaleString()} code sections`,
    info.languages.join(", "),
    `commit ${info.commit.slice(0, 7)}`,
    `indexed in ${seconds} s for $${info.index_cost_usd.toFixed(2)}${info.cached ? " (reused)" : ""}`,
    skipped ? `${skipped.toLocaleString()} files skipped (binary, vendored, generated or too large)` : "",
    info.search === "keyword" ? "keyword search only" : "",
  ].filter(Boolean).join(" · ");
}

async function loadRepo(url) {
  const mine = ++session;
  $("load").disabled = true;
  setStatus("Starting");
  try {
    const info = await stream("/api/index", { url }, (e) => mine === session && setStatus(e.text));
    if (mine !== session) return;
    repo = info;
    history = [];
    $("messages").replaceChildren();
    $("map-title").textContent = `${info.owner}/${info.name}`;
    $("facts").textContent = facts(info);
    $("map-body").replaceChildren(el("p", { className: "note", textContent: "Drawing the map" }));
    $("welcome").hidden = true;
    $("workspace").hidden = false;
    $("ask").disabled = !canAsk;
    if (!canAsk) {
      $("messages").append(el("p", { className: "note",
        textContent: "Questions need an Anthropic API key. Set ANTHROPIC_API_KEY in the .env file and restart the server." }));
    }
    setStatus("");
    $("load").disabled = false;
    const map = await (await post("/api/map", { repo: info.id })).json();
    const parts = await renderMap(map);
    if (mine === session) $("map-body").replaceChildren(...parts);
  } catch (error) {
    if (mine === session) setStatus(error.message, true);
  } finally {
    if (mine === session) $("load").disabled = false;
  }
}

// --- chat -----------------------------------------------------------------------------------------------------

const STEP_TEXT = {
  search_code: "Searched for", open_file: "Read", list_directory: "Listed", find_references: "Looked up uses of",
  check_citations: "Citation check:",
};

async function ask(question) {
  const mine = session;
  const steps = el("ul", { className: "steps" });
  const block = el("div", {}, el("p", { className: "question", textContent: question }), steps);
  $("messages").append(block);
  const pending = el("li", { textContent: "Reading the code" });
  steps.append(pending);
  const follow = () => { $("messages").scrollTop = $("messages").scrollHeight; };
  follow();
  $("ask").disabled = true;
  try {
    const answer = await stream("/api/ask", { repo: repo.id, question, history: history.slice(-3) }, (e) => {
      pending.before(el("li", { textContent: `${STEP_TEXT[e.tool] ?? e.tool} ${e.detail}` }));
      follow();
    });
    if (mine !== session) return;
    pending.remove();
    const count = steps.children.length;
    if (count) {
      const details = el("details", {}, el("summary", { textContent: count === 1 ? "1 step" : `${count} steps` }));
      steps.replaceWith(details);
      details.append(steps);
    }
    if (!answer.verified) {
      block.append(el("p", { className: "warning", textContent: answer.citations.length
        ? "Some citations failed the check and were removed. Treat claims without a link as unconfirmed."
        : "This answer has no citation that passed the check. Treat it as unconfirmed." }));
    }
    block.append(renderMarkdown(answer.text, answer.citations));
    block.append(el("p", { className: "meta", textContent: `${answer.seconds} s, $${answer.cost_usd.toFixed(3)}` }));
    if (answer.status === "answered" || answer.status === "not_found") history.push({ question, answer: answer.text });
    follow();
  } catch (error) {
    pending.remove();
    block.append(el("p", { className: "warning", textContent: error.message }));
  } finally {
    if (mine === session) $("ask").disabled = !canAsk;
  }
}

// --- wiring ---------------------------------------------------------------------------------------------------

$("repo-form").addEventListener("submit", (event) => {
  event.preventDefault();
  loadRepo($("url").value.trim());
});
$("ask-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question || $("ask").disabled) return;
  $("question").value = "";
  ask(question);
});
$("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("ask-form").requestSubmit();
  }
});
$("source-close").addEventListener("click", () => $("source").close());
$("source").addEventListener("click", (event) => { if (event.target === $("source")) $("source").close(); });
$("examples").append(...EXAMPLES.map((slug) => el("li", {}, el("button", {
  type: "button", textContent: slug,
  onclick: () => { $("url").value = `https://github.com/${slug}`; loadRepo($("url").value); },
}))));
fetch("/api/config").then((r) => r.json()).then((c) => { canAsk = c.can_ask; }).catch(() => {});
