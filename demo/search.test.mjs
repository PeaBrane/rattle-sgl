import assert from "node:assert/strict";
import {File} from "node:buffer";
import {randomUUID} from "node:crypto";
import {readFileSync} from "node:fs";
import {test} from "node:test";
import {setImmediate as flush} from "node:timers/promises";
import {runInNewContext} from "node:vm";

const html = readFileSync(new URL("./space/index.html", import.meta.url), "utf8");
const script = html.split('<script type="module">')[1].split("</script>")[0];
const planning = {type: "search", phase: "planning"};
const searching = {type: "search", phase: "searching", query: "Kyoto 京都 <img>"};
const sources = {...searching, phase: "sources", provider: "Tavily", sources: [
  {url: "https://example.org/a", title: "<script>untrusted</script>"},
  {url: "javascript:alert(1)", title: "invalid"},
  {url: "https://en.wikipedia.org/wiki/Kyoto", title: "Kyoto"},
  {url: "https://example.org/extra", title: "fourth"},
]};
const start = {type: "start"};
const done = {type: "done", text: "[not clickable](https://model.example/)"};
const direct = {type: "search", phase: "direct"};
const batch = {type: "search", phase: "batch", calls: [
  {tool: "local_time", query: "Tokyo"},
  {tool: "weather", query: "Tokyo"},
  {tool: "taxi", query: "Tokyo 10 km USD"},
  {tool: "web_search", query: "Tokyo transit <script>"},
]};
const results = {type: "search", phase: "results", results: [
  {...batch.calls[0], provider: "Open-Meteo", result: "Tokyo\n09:30", sources: [
    {url: "https://open-meteo.com/", title: "Open-Meteo"}]},
  {...batch.calls[1], error: "Unavailable <img src=x>"},
  {...batch.calls[2], provider: "Rates", result: "Estimate <b>only</b>", sources: [
    {url: "https://www.ecb.europa.eu/", title: "ECB"},
    {url: "https://example.org/tariffs", title: "Tariff"}]},
  {...batch.calls[3], provider: "Tavily", sources: sources.sources},
]};

// Run the page's actual event handlers, request and stream reader without a browser.
class Element extends EventTarget {
  style = {};
  value = "";
  classList = {toggle() {}, add() {}};
  children = [];
  get textContent() {
    return this.children.map(child => typeof child === "string" ? child : child.textContent).join("");
  }
  set textContent(text) { this.replaceChildren(String(text)); }
  attrs = new Map();
  constructor(name) { super(); this.localName = name; }
  getAttribute(key) { return this.attrs.get(key); }
  setAttribute(key, value) { this.attrs.set(key, String(value)); }
  removeAttribute(key) { this.attrs.delete(key); }
  hasAttribute(key) { return this.attrs.has(key); }
  click() { if (!this.disabled) this.dispatchEvent(new Event("click")); }
  cloneNode() {
    const copy = new Element(this.localName);
    if (this.localName === "reply-template") {
      copy.querySelector(".sources").hidden = copy.querySelector(".tool-batch").hidden = true;
      copy.querySelector(".reasoning").hidden = true;
    }
    return copy;
  }
  append(...nodes) { this.children.push(...nodes); }
  appendChild(node) { this.append(node); return node; }
  replaceChildren(...nodes) { this.children = nodes; }
  querySelectorAll() { return []; }
  querySelector(key) { return this[key] ??= new Element(key); }
  get lastElementChild() { return this.querySelector("last"); }
  remove() {}
  focus() {}
}

function page(lite = false) {
  const nodes = {};
  for (const [tag, id] of html.matchAll(/<[^<>]*\bid="([^"]+)"[^<>]*>/g)) {
    const node = nodes[id] = new Element(id);
    node.hidden = tag.includes(" hidden");
    for (const [, key, value] of tag.matchAll(/([\w-]+)="([^"]*)"/g)) node.setAttribute(key, value);
    if (id.endsWith("-template")) node.content = {firstElementChild: new Element(id)};
  }
  if (!lite) nodes["search-control"].hidden = false;
  const file = nodes["tool-file"];
  Object.defineProperty(file, "value", {set(value) { if (value === "") this.files = []; }});
  function select(tool) {
    nodes.tool.value = tool;
    nodes.tool.dispatchEvent(new Event("change"));
  }
  function choose(document) {
    file.files = [document];
    file.dispatchEvent(new Event("change"));
  }
  const calls = [];
  const timers = new Set();
  const window = {};
  window.parent = window;
  const send = runInNewContext(script + "\nsend", {
    window, crypto: {randomUUID}, performance, URL, AbortController, TextDecoder,
    setTimeout(fn) { timers.add(fn); return fn; },
    clearTimeout(fn) { timers.delete(fn); },
    document: {getElementById: id => nodes[id], createElement: tag => new Element(tag),
               createDocumentFragment: () => new Element("fragment")},
    requestAnimationFrame: () => 1, matchMedia: () => ({matches: false}),
    async fetch(url, {body, signal}) {
      const call = {url, body: JSON.parse(body), signal};
      calls.push(call);
      return {ok: true, body: new ReadableStream({start(controller) { call.stream = controller; }})};
    },
  });
  async function ask(prompt = "First question") {
    nodes.message.value = prompt;
    const before = calls.length;
    const finished = send();
    await flush();
    assert.equal(calls.length, before + 1);
    const {url, body, signal, stream} = calls.at(-1);
    assert.equal(url, "/chat");
    const reply = nodes.messages.children.at(-1);
    async function push(...frames) {
      const data = new TextEncoder().encode(frames.map(frame => JSON.stringify(frame)).join("\n") + "\n");
      for (let i = 0; i < data.length; i += 7) stream.enqueue(data.slice(i, i + 7));
      await flush();
    }
    return {reply, body, signal, push, finished};
  }
  return {nodes, calls, ask, send, select, choose, file, timers, disclosure: nodes["search-disclosure"]};
}

test("Auto is disclosed before submitting, resets on new chat and stays unavailable in Lite", async () => {
  assert.equal(html.match(/id="search-control" hidden/g).length, 1);
  const options = id => [...html.split('<select id="' + id + '"')[1].split("</select>")[0]
    .matchAll(/<option value="(\w*)"/g)].map(match => match[1]);
  assert.deepEqual(options("tool"),
    ["auto", "", "web_search", "read_result", "calculate", "search_document", "weather", "local_time"]);
  assert.deepEqual(options("thinking"), ["off", "low", "medium", "high"]);
  for (const lite of [false, true]) {
    const {nodes, ask, select, disclosure, calls} = page(lite);
    assert.equal(nodes.tool.value, lite ? "" : "auto");
    assert.equal(nodes.tokyo.hidden, lite);
    assert.equal(nodes.kyoto.hidden, !lite);
    assert.equal(disclosure.hidden, lite);
    if (!lite) assert.match(disclosure.textContent, /generated queries.*Tavily.*Wikipedia.*city names.*Open-Meteo.*ECB/);
    const first = await ask();
    assert.equal(first.body.max_tokens, lite ? 128 : 384);
    assert.ok(!("thinking" in first.body));
    if (lite) assert.ok(!("tool" in first.body));
    else assert.equal(first.body.tool, "auto");
    if (!lite) await first.push(planning, direct);
    await first.push(start, done);
    await first.finished;
    assert.equal(first.reply.querySelector(".reasoning").hidden, true);
    assert.equal(first.reply.querySelector(".sources").hidden, true);
    assert.equal(first.reply.querySelector(".tool-batch").hidden, true);
    assert.equal(nodes["engine-status"].textContent, "Complete");
    select("web_search");
    assert.equal(disclosure.hidden, lite);
    if (!lite) assert.match(disclosure.textContent, /current message may be sent to Tavily and Wikipedia/);
    assert.equal(calls.length, 1);
    const second = await ask("Second question");
    assert.ok(!("search" in second.body));
    if (lite) assert.ok(!("tool" in second.body));
    else assert.equal(second.body.tool, "web_search");
    nodes["new-chat"].click();
    assert.equal(nodes.tool.value, lite ? "" : "auto");
    assert.equal(disclosure.hidden, lite);
    await second.push(sources, done);
    await second.finished;
    assert.deepEqual(nodes.messages.children, [nodes.empty]);
  }
});

const thought = {type: "update", reasoning: "京都 <img src=x>", text: "", thinking: true};

test("Only actual reasoning animates, stays expandable and never enters history", async () => {
  const {nodes, ask} = page();
  nodes.thinking.value = "medium";
  const turn = await ask();
  assert.equal(turn.body.thinking, "medium");
  assert.equal(nodes.thinking.disabled, true);
  const row = turn.reply.querySelector(".reasoning");
  const pending = turn.reply.querySelector(".pending");
  assert.equal(row.hidden, true);
  await turn.push(planning);
  assert.equal(pending.textContent, "Selecting tools…");
  await turn.push(batch, results, start, {...thought, reasoning: ""});
  assert.equal(row.hidden, true);
  assert.equal(pending.textContent, "Waiting for the model…");
  await turn.push(thought);
  assert.equal(row.hidden, false);
  assert.ok(!row.open);
  assert.ok(row.hasAttribute("data-streaming"));
  assert.equal(row.querySelector("p").textContent, thought.reasoning);
  assert.equal(pending.hidden, true);
  assert.equal(nodes["engine-status"].textContent, "Thinking");
  row.open = true;
  const closed = {...thought, thinking: false};
  await turn.push(closed);
  assert.equal(row.hasAttribute("data-streaming"), false);
  assert.equal(row.open, true);
  assert.equal(pending.hidden, false);
  assert.equal(nodes["engine-status"].textContent, "Waiting");
  await turn.push({...closed, text: "Hello"});
  assert.equal(nodes["engine-status"].textContent, "Generating");
  await turn.push({...closed, type: "done", text: "Hello"});
  await turn.finished;
  assert.equal(row.open, true);
  assert.equal(nodes.thinking.disabled, false);
  nodes.thinking.value = "off";
  const next = await ask("And?");
  assert.deepEqual(next.body.messages.map(m => m.content), ["First question", "Hello", "And?"]);
  await next.push(planning, direct, start, thought, done);
  await next.finished;
  assert.equal(next.reply.querySelector(".reasoning").hidden, true);
});

test("Stalled reasoning resumes only on growth and reports a forced close separately", async () => {
  const {nodes, ask, select, timers} = page();
  select("");
  nodes.thinking.value = "low";
  const turn = await ask();
  const row = turn.reply.querySelector(".reasoning");
  await turn.push(start, thought);
  const [expire] = timers;
  await turn.push(thought);
  assert.ok(timers.has(expire));
  expire();
  assert.equal(row.hasAttribute("data-streaming"), false);
  assert.equal(turn.reply.querySelector(".pending").hidden, false);
  await turn.push(thought);
  assert.equal(nodes["engine-status"].textContent, "Waiting");
  const more = {...thought, reasoning: thought.reasoning + " more"};
  await turn.push(more);
  expire();
  assert.equal(nodes["engine-status"].textContent, "Thinking");
  const closed = {...more, thinking: false, reasoning_end: "budget"};
  await turn.push(closed, {...closed, text: "**"});
  assert.equal(timers.size, 0);
  assert.equal(nodes["engine-status"].textContent, "Waiting");
  assert.equal(turn.reply.querySelector(".answer").hidden, true);
  assert.doesNotMatch(turn.reply.querySelector(".metrics").textContent, /first answer/);
  await turn.push({...closed, text: "**Yes**", type: "done"});
  await turn.finished;
  assert.equal(row.querySelector("summary").textContent, "Reasoning · token limit");
  assert.match(turn.reply.querySelector(".metrics").textContent, /first answer/);
});

test("An empty Markdown block never counts as a visible reply or enters history", async () => {
  const {nodes, ask} = page();
  const turn = await ask();
  await turn.push(start, {...done, text: "**"});
  await turn.finished;
  assert.match(nodes.notice.textContent, /empty reply/);
  const retry = await ask("retry");
  assert.equal(retry.body.messages.length, 1);
  await retry.push(start, done);
  await retry.finished;
});

test("Stop, failure and time limit end reasoning and fence late content before any answer", async () => {
  for (const exit of ["stop", "error", "time"]) {
    const {nodes, ask, select, timers} = page();
    select("");
    nodes.thinking.value = "high";
    const turn = await ask();
    const row = turn.reply.querySelector(".reasoning");
    await turn.push(start, thought);
    if (exit === "stop") {
      nodes.send.click();
      assert.equal(turn.signal.aborted, true);
      await turn.push(done);
    } else {
      await turn.push(exit === "error" ? {type: "error", message: "Busy"} :
        {...thought, type: "done", reason: "time"});
    }
    await turn.finished;
    assert.equal(row.hasAttribute("data-streaming"), false);
    assert.equal(timers.size, 0);
    const retry = await ask("Try again");
    assert.equal(retry.body.messages.length, 1);
    await retry.push(start, done);
    await retry.finished;
  }
});

test("Off survives New chat and omits tools and documents entirely", async () => {
  const {nodes, select, ask, disclosure} = page();
  select("");
  nodes["new-chat"].click();
  assert.equal(nodes.tool.value, "");
  assert.equal(disclosure.hidden, true);
  assert.equal(nodes.tokyo.hidden, true);
  const turn = await ask();
  assert.deepEqual(Object.keys(turn.body).sort(), ["id", "max_tokens", "messages", "session"]);
  await turn.push(start, done);
  await turn.finished;
});

test("Auto folds mixed outputs and safe sources into one summary that flags partial failure", async () => {
  const {nodes, ask, calls} = page();
  const turn = await ask("Tokyo trip");
  const details = turn.reply.querySelector(".tool-batch");
  await turn.push(planning, batch);
  assert.equal(details.hidden, true);
  assert.match(nodes.announcement.textContent, /local time.*weather.*taxi estimate.*web search/);
  await turn.push({...results, text: "private plan", rate: 12345});
  assert.equal(nodes.rate.hidden, true);
  assert.equal(details.hidden, false);
  assert.ok(!details.open);
  assert.match(details.querySelector("summary").textContent, /Local time.*Weather unavailable.*Taxi estimate.*Web search/);
  const [clock, weather, taxi, web] = details.children;
  assert.equal(clock.querySelector(".tool-result").textContent, results.results[0].result);
  assert.ok(weather.querySelector("p").textContent.includes(results.results[1].error));
  assert.equal(taxi.querySelector(".tool-result").textContent, results.results[2].result);
  assert.deepEqual(taxi.querySelector("ol").children.map(item => item.children[0].href),
    results.results[2].sources.map(source => source.url));
  assert.ok(web.querySelector("p").textContent.includes(batch.calls[3].query));
  assert.equal(web.querySelector(".tool-result").hidden, true);
  assert.deepEqual(web.querySelector("ol").children.map(item => item.value), [1, 3]);
  await turn.push(start, {type: "update", text: "Answer"}, done);
  await turn.finished;
  assert.equal(calls.length, 1);
  const next = await ask("Follow up");
  assert.deepEqual(next.body.messages.map(m => m.content), ["Tokyo trip", done.text, "Follow up"]);
  const more = [{tool: "currency", query: "10 EUR in USD"}, {tool: "calculate", query: "1 + 2"},
    {tool: "read_result", query: "Kyoto"}];
  await next.push(planning, {...batch, calls: more}, {...results, results: [
    {...more[0], provider: "Rates", result: "Example rate", sources: []},
    {...more[1], provider: "Calculator", result: "3", sources: []},
    {...more[2], provider: "Wikipedia", sources: [sources.sources[2]]},
  ]}, start, done);
  await next.finished;
  assert.equal(nodes["engine-status"].textContent, "Complete");
  assert.equal(next.reply.querySelector(".tool-batch").children.length, 3);
});

test("Auto groups repeated tools while retaining distinct results for each city", async () => {
  const {nodes, ask} = page();
  const turn = await ask("What time is it in Denver and London?");
  const calls = ["Denver", "London"].map(query => ({tool: "local_time", query}));
  await turn.push(planning, {...batch, calls});
  assert.equal(nodes.announcement.textContent.match(/local time/gi).length, 1);
  const rows = calls.map((call, i) => ({...call, provider: "Open-Meteo", sources: [],
    result: ["Denver 07:30 AM", "London 02:30 PM"][i]}));
  await turn.push({...results, results: rows}, start, done);
  await turn.finished;
  const details = turn.reply.querySelector(".tool-batch");
  assert.equal(details.querySelector("summary").textContent, "Local time");
  assert.deepEqual(details.children.map(row => row.querySelector(".tool-result").textContent),
    rows.map(row => row.result));
});

test("Auto refuses unexpected tools, extra calls and unpaired or out-of-order results", async () => {
  for (const frames of [
    [{...batch, calls: [{tool: "search_document", query: "private"}]}],
    [{...batch, calls: [...batch.calls, batch.calls[0]]}],
    [results],
    [batch, {...results, results: results.results.slice(1)}],
    [batch, {...results, results: [...results.results].reverse()}],
    [batch, {...results, results: [...results.results.slice(0, 3), {...results.results[3], query: "other"}]}],
    [batch, {...results, results: [...results.results.slice(0, 3), {...results.results[3], provider: "Rates"}]}],
  ]) {
    const {nodes, ask} = page();
    const turn = await ask();
    await turn.push(planning, ...frames, done);
    await turn.finished;
    assert.equal(turn.reply.querySelector(".tool-batch").hidden, true);
    assert.equal(nodes["engine-status"].textContent, "Unavailable");
    assert.equal(nodes.message.value, "First question");
  }
});

test("Stop fences late Auto frames during planning, dispatch, results and direct replies", async () => {
  for (const frames of [[planning], [planning, batch], [planning, batch, results], [planning, direct]]) {
    const {nodes, ask, calls} = page();
    const turn = await ask();
    await turn.push(...frames);
    nodes.send.click();
    assert.equal(calls.at(-1).url, "/stop");
    assert.equal(calls.at(-1).body.id, turn.body.id);
    assert.ok(turn.signal.aborted);
    const retry = await ask("Try again");
    await turn.push(results, start, done);
    await turn.finished;
    assert.equal(retry.body.messages.length, 1);
    await retry.push(planning, direct, start, done);
    await retry.finished;
    assert.equal(retry.reply.querySelector(".tool-batch").hidden, true);
    assert.equal(nodes["engine-status"].textContent, "Complete");
  }
});

test("split search frames, safe ordered external links, model-only metrics and history", async () => {
  const {nodes, ask, select} = page();
  select("web_search");
  const turn = await ask();
  const summary = turn.reply.querySelector(".sources");
  assert.equal(nodes.tool.disabled, true);
  await turn.push(planning);
  assert.match(nodes.announcement.textContent, /Preparing the selected tool/);
  await turn.push({...searching, text: "private plan", rate: 100});
  assert.ok(nodes.announcement.textContent.includes(searching.query));
  assert.equal(nodes.rate.hidden, true);
  await turn.push(sources, start);
  assert.ok(summary.querySelector("p").textContent.includes("Tavily"));
  const items = summary.querySelector("ol").children;
  assert.deepEqual(items.map(item => item.value), [1, 3]);
  assert.deepEqual(items.map(item => item.children[0].href), [sources.sources[0].url, sources.sources[2].url]);
  const link = items[0].children[0];
  assert.equal(link.target, "_blank");
  assert.equal(link.rel, "noopener noreferrer");
  assert.equal(link.children[0].textContent, sources.sources[0].title);
  assert.equal(link.children[1].textContent, "example.org");
  await turn.push({type: "update", text: "Hi"}, done);
  await turn.finished;
  assert.equal(nodes.tool.disabled, false);
  select("");
  const next = await ask("Follow up");
  assert.ok(!("tool" in next.body));
  assert.deepEqual(next.body.messages.map(m => m.content), ["First question", done.text, "Follow up"]);
  await next.push(start, done);
  await next.finished;
});

test("read mode drops unsafe Wikipedia links", async () => {
  const {ask, select, disclosure} = page();
  select("read_result");
  assert.match(disclosure.textContent, /Tavily and Wikipedia/);
  const next = await ask();
  assert.equal(next.body.tool, "read_result");
  await next.push(planning, searching, {...sources, provider: "Wikipedia", sources:
    ["https://user:pass@example.org", "http://example.org", "https://["].map(url => ({url}))}, start, done);
  await next.finished;
  const summary = next.reply.querySelector(".sources");
  assert.match(summary.querySelector("p").textContent, /Wikipedia/);
  assert.equal(summary.querySelector("ol").children.length, 0);
});

test("Stop and errors restore unsent text at every search stage and fence late frames", async () => {
  for (const frames of [[planning], [planning, searching], [planning, searching, sources]]) {
    for (const stop of [false, true]) {
      const {nodes, ask, select, calls} = page();
      select("web_search");
      const turn = await ask();
      await turn.push(...frames);
      if (stop) {
        nodes.send.click();
        assert.equal(calls.at(-1).url, "/stop");
        assert.equal(calls.at(-1).body.id, turn.body.id);
        assert.ok(turn.signal.aborted);
        await turn.push(start, done);
      } else {
        await turn.push({type: "error", message: "Search unavailable"}, done);
        assert.equal(nodes.notice.textContent, "Search unavailable");
      }
      await turn.finished;
      assert.equal(nodes.message.value, "First question");
      assert.equal(nodes.tool.disabled, false);
      const retry = await ask();
      assert.equal(retry.body.messages.length, 1);
      await retry.push(planning, searching, sources, start, done);
      await retry.finished;
      assert.equal(nodes["engine-status"].textContent, "Complete");
    }
  }
});

test("calculator, weather and local time show tool evidence outside the model reply", async () => {
  const attribution = [
    {url: "https://open-meteo.com/", title: "Summarized data by Open-Meteo"},
    {url: "https://www.geonames.org/", title: "Locations by GeoNames"},
    {url: "https://creativecommons.org/licenses/by/4.0/", title: "CC BY 4.0"},
  ];
  for (const tool of ["calculate", "weather", "local_time"]) {
    const {ask, select, disclosure} = page();
    select(tool);
    const calc = tool === "calculate";
    assert.match(disclosure.textContent, calc ? /unit conversions.*date math/ : /city.*sent|city.*sends.*Open-Meteo/);
    const turn = await ask(calc ? "12 mi to km" : "Kyoto");
    assert.equal(turn.body.tool, tool);
    assert.ok(!("document" in turn.body));
    const links = calc ? [] : attribution;
    const result = calc ? "19.312128 km" : "Kyoto, Japan\n<em>example</em>";
    const query = turn.body.messages[0].content;
    await turn.push(planning, {...searching, query}, {...sources, query, result,
      provider: calc ? "Calculator" : "Open-Meteo", sources: links}, start, done);
    await turn.finished;
    const summary = turn.reply.querySelector(".sources");
    assert.equal(summary.querySelector(".tool-result").textContent, result);
    assert.deepEqual(summary.querySelector("ol").children.map(item => item.children[0].href),
      links.map(link => link.url));
  }
});

test("file search sends UTF-8 text once without a filename and keeps extracts out of follow-ups", async () => {
  const {nodes, calls, ask, select, choose, file, disclosure} = page();
  const text = "京都\n<img src=x>\nhttps://example.org/";
  select("search_document");
  assert.equal(file.hidden, false);
  assert.match(disclosure.textContent, /128 KiB.*only to this Space/);
  choose(new File([text], "private-name.MD"));
  assert.equal(calls.length, 0);
  const turn = await ask("Japan");
  assert.equal(file.disabled, true);
  assert.deepEqual(Object.keys(turn.body).sort(), ["document", "id", "max_tokens", "messages", "session", "tool"]);
  assert.equal(turn.body.document, text);
  assert.equal(turn.body.tool, "search_document");
  assert.ok(!JSON.stringify(turn.body).includes("private-name"));
  await turn.push(planning, searching, {...sources, provider: "Document", result: text, sources: []}, start, done);
  await turn.finished;
  const summary = turn.reply.querySelector(".sources");
  assert.equal(summary.querySelector(".tool-result").textContent, text);
  assert.equal(summary.querySelector("ol").children.length, 0);
  select("web_search");
  assert.equal(file.hidden, true);
  assert.equal(file.files.length, 0);
  const next = await ask("Follow up");
  assert.equal(next.body.tool, "web_search");
  assert.ok(!("document" in next.body));
  assert.deepEqual(next.body.messages.map(m => m.content), ["Japan", done.text, "Follow up"]);
  await next.push(start, done);
  await next.finished;
  select("search_document");
  assert.equal(file.files.length, 0);
  choose(new File(["test"], "private.txt"));
  nodes["new-chat"].click();
  assert.equal(file.files.length, 0);
  assert.equal(file.hidden, true);
});

test("file selection requires a supported nonempty plain UTF-8 file of at most 128 KiB", async () => {
  const {nodes, calls, send, select, choose} = page();
  select("search_document");
  nodes.message.value = "keywords";
  await send();
  assert.match(nodes.notice.textContent, /Choose/);
  for (const file of [
    new File(["bad"], "invalid.md.exe"), new File([""], "empty.csv"),
    new File(["a".repeat(128 * 1024 + 1)], "large.txt"), new File(["a\x00b"], "binary.txt"),
    new File([Uint8Array.of(0xff)], "invalid.md"), new File(["  \n "], "blank.json"),
  ]) {
    choose(file);
    await send();
    assert.equal(calls.length, 0);
    assert.match(nodes.notice.textContent, /Choose/);
  }
  for (const ext of ["txt", "md", "csv", "json"]) {
    choose(new File(["a".repeat(128 * 1024)], "limit." + ext));
    assert.equal(nodes.send.disabled, false);
    assert.equal(nodes.notice.hidden, true);
  }
});

test("Stop and New chat discard a late file read before /chat", async () => {
  for (const button of ["send", "new-chat"]) {
    const {nodes, calls, send, select, choose, ask} = page();
    select("search_document");
    let resolve;
    const bytes = new Promise(finish => { resolve = finish; });
    choose({name: "file.csv", size: 3, arrayBuffer: () => bytes});
    nodes.message.value = "keywords";
    const pending = send();
    assert.equal(nodes.tool.disabled, true);
    nodes[button].click();
    select("");
    const next = await ask("unrelated");
    resolve(new TextEncoder().encode("abc").buffer);
    await pending;
    assert.deepEqual(calls.filter(c => c.url === "/chat").map(c => c.body), [next.body]);
    assert.ok(!("document" in next.body));
    await next.push(start, done);
    await next.finished;
  }
});
