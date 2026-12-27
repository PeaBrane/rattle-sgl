import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {test} from "node:test";
import {runInNewContext} from "node:vm";

const html = readFileSync(new URL("./space/index.html", import.meta.url), "utf8");
const code = html.slice(html.indexOf("function visitorQuota()"), html.indexOf("const node ="));
const hub = "https://huggingface.co";

function frame({embedded=true, tickets=[], confirm=true} = {}) {
  const probes = [];
  const sent = [];
  let handler;
  const window = {
    location: {hostname: "peabrane-rattle-sgl.hf.space"},
    addEventListener: (name, fn) => { handler = fn; },
    removeEventListener: () => { handler = null; },
  };
  const parent = {
    postMessage(data, origin, ports) {
      assert.equal(origin, hub);
      probes.push(data);
      if (data === "supports-zerogpu-headers") {
        handler({origin: "https://example.org", source: parent, data});
        handler({origin: hub, source: {}, data});
        if (confirm) handler({origin: hub, source: parent, data});
        return;
      }
      assert.equal(data, "zerogpu-headers");
      if (tickets.length) ports[0].postMessage(tickets.shift());
    },
  };
  window.parent = embedded ? parent : window;
  const status = {};
  const submit = runInNewContext(code + "\nsubmitTurn", {
    window, MessageChannel, Headers, clearTimeout, document: {getElementById: () => status},
    setTimeout: fn => setTimeout(fn, 80),
    fetch: (url, init) => { sent.push({url, ...init}); },
  });
  return {submit, probes, sent, status};
}

test("forward the actual Hub token and UUID pair, refresh per turn and discard other headers", async () => {
  const {submit, probes, sent} = frame({tickets: [
    {"X-ZeroGPU-Token": "1:first", "X-ZeroGPU-UUID": "a", Authorization: "discard"},
    {"x-zerogpu-token": "2:next", "X-ZeroGPU-UUID": "b"},
    {"X-ZeroGPU-UUID": "c", "x-ip-token": "discard"},
  ]});
  for (let i = 0; i < 3; ++i) await submit({controller: new AbortController()}, {content: "private"});
  assert.deepEqual(probes, ["supports-zerogpu-headers", ...Array(3).fill("zerogpu-headers")]);
  assert.deepEqual(sent.map(req => req.headers["X-ZeroGPU-Token"]), ["1:first", "2:next", undefined]);
  assert.deepEqual(sent.map(req => req.headers["X-ZeroGPU-UUID"]), ["a", "b", "c"]);
  for (const req of sent) {
    assert.equal(req.url, "/chat");
    assert.equal(req.redirect, "error");
    assert.equal(req.headers.Authorization, undefined);
    assert.equal(req.headers["x-ip-token"], undefined);
    assert.deepEqual(JSON.parse(req.body), {content: "private"});
  }
});

test("untrusted frames, standalone visits and an unresponsive parent can chat anonymously", async () => {
  for (const options of [{confirm: false}, {embedded: false}, {tickets: []}]) {
    const {submit, probes, sent, status} = frame(options);
    await submit({controller: new AbortController()}, {});
    assert.equal(sent[0].headers["X-ZeroGPU-Token"], undefined);
    assert.match(status.textContent, /No Hub ticket/);
    if (options.confirm === false) assert.ok(!probes.includes("zerogpu-headers"));
    if (options.embedded === false) assert.equal(probes.length, 0);
  }
});

test("Stop while waiting for the parent prevents a late request", async () => {
  const {submit, sent} = frame({tickets: [{"X-ZeroGPU-Token": "unused"}]});
  const controller = new AbortController();
  const pending = submit({controller}, {});
  controller.abort();
  await assert.rejects(pending, {name: "AbortError"});
  assert.equal(sent.length, 0);
});
