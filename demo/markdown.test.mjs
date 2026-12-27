import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {test} from "node:test";
import {runInNewContext, Script} from "node:vm";

const html = readFileSync(new URL("./space/index.html", import.meta.url), "utf8");
const script = html.split('<script type="module">')[1].split("</script>")[0];
new Script(script);
class Node {
  children = [];
  constructor(name) { this.localName = name; }
  append(child) { this.children.push(child); }
  replaceChildren(child) { this.children = [child]; }
  set textContent(text) { this.children = [text]; }
  get textContent() { return this.children.map(c => c.textContent ?? c).join(""); }
  all(name) {
    return [this, ...this.children.flatMap(c => c instanceof Node ? c.all() : [])]
      .filter(c => !name || c.localName === name);
  }
}
const document = {createDocumentFragment: () => new Node("fragment"), createElement: name => new Node(name)};
const render = runInNewContext(script.slice(script.indexOf("function renderAnswer"), script.indexOf("function handleFrame")) +
  "\nrenderAnswer", {document});

test("streamed bold, nested emphasis, headings, table and truncation", () => {
  const root = new Node("root");
  const source = "A **key misunderstanding**.\n\n---\n### ✅ **What *Actually* Works**\n" +
    "| **Resource** | Tier |\n|---|:---:|\n| GPU | **Free** |\n| CPU | **Part";
  for (let i = 1; i <= source.length; i++) render(root, source.slice(0, i));
  assert.deepEqual(root.all("strong").map(n => n.textContent),
    ["key misunderstanding", "What Actually Works", "Resource", "Free", "Part"]);
  assert.equal(root.all("em")[0].textContent, "Actually");
  assert.equal(root.all("h4")[0].textContent, "✅ What Actually Works");
  assert.equal(root.all("hr").length, 1);
  assert.equal(root.all("td").length, 4);
  assert.doesNotMatch(root.textContent, /\*\*|###/);
});
test("math and literal code survive, model HTML stays inert", () => {
  const root = new Node("root");
  render(root, "2 * 4 = 8\n- `**literal**`\n- <img src=x onerror=alert(1)>\n\n```html\n<script>**X**</script>");
  assert.equal(root.all("li").length, 2);
  assert.equal(root.all("img").length + root.all("script").length + root.all("strong").length, 0);
  assert.ok(root.textContent.startsWith("2 * 4 = 8"));
  assert.deepEqual(root.all("code").map(n => n.textContent), ["**literal**", "<script>**X**</script>"]);
  render(root, "fresh");
  assert.equal(root.textContent, "fresh");
});
