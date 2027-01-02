// What the web page makes of the Markdown of a model, and of the names of the files of a repository. Needs Node: `node tests/page.mjs`.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const app = readFileSync(new URL("../crates/inferllm-server/src/page/app.js", import.meta.url), "utf8");
const start = app.indexOf("// Markdown, the part");
const code = app.slice(start, app.indexOf("// -----", start));
assert.ok(start > 0 && code.length > 1000);

/** An element as text, which is enough to compare. */
class Fake {
  constructor(tag, inside) {
    Object.assign(this, { tag, inside });
  }
  append(...more) {
    this.inside.push(...more);
  }
  get lastElementChild() {
    return this.inside.findLast((x) => x instanceof Fake);
  }
  toString() {
    return `<${this.tag}>${this.inside.join("")}</${this.tag}>`;
  }
}
const make = (tag, props, ...inside) => new Fake(tag + (props?.start > 1 ? props.start : ""), inside);
const formatted = new Function("make", `${code}; return formatted;`)(make);
const same = (text, html) => assert.equal(formatted(text).join(""), html, text);

same("one\ntwo\n\nthree", "<p>one\ntwo</p><p>three</p>");
same("## A **b**\ntext", "<h4>A <strong>b</strong></h4><p>text</p>");
same("**`x`** and *y* but 2*3*4 and * z", "<p><strong><code>x</code></strong> and <em>y</em> but 2*3*4 and * z</p>");
same("- a\n  1. b\n  2. c\n- d\n\ntext", "<ul><li>a<ol><li>b</li><li>c</li></ol></li><li>d</li></ul><p>text</p>");
same("- a\n1. b", "<ul><li>a</li></ul><ol><li>b</li></ol>");
same("- a\n  - b\n  1. c", "<ul><li>a<ul><li>b</li></ul><ol><li>c</li></ol></li></ul>");
same("1. a\n\n2. b\n   more", "<ol><li>a</li><li>b\nmore</li></ol>");
same("1. a\n   ```sh\n   ls\n     x\n   ```\n2. b", "<ol><li>a</li></ol><pre><code>ls\n  x</code></pre><ol2><li>b</li></ol2>");
same("|a|b|\n|---|:-:|\n|1|`2`|\nend", "<div><table><thead><tr><th>a</th><th>b</th></tr></thead><tbody><tr><td>1</td><td><code>2</code></td></tr></tbody></table></div><p>end</p>");
same("a\n\n---\n", "<p>a</p><hr></hr>");
// Half written, and what is not Markdown.
same("```rust\nfn", "<pre><code>fn</code></pre>");
same("```", "<pre><code></code></pre>");
same("|a|b|\n|--", "<p>|a|b|\n|--</p>");
same("**a", "<p>**a</p>");
same("<img src=x onerror=alert(1)>", "<p><img src=x onerror=alert(1)></p>");
// A text can ask for any depth, and is read again with every token.
const deep = Array.from({ length: 200 }, (_, i) => " ".repeat(2 * i) + "- x").join("\n");
assert.equal(formatted(deep).join("").split("<ul>").length - 1, 8);
for (const hard of ["*a ", "`", "**", "| ", "- ", "|-", "* ", "\n", " ", "#", "```\n", "- a\n\n"]) {
  const before = performance.now();
  formatted(hard.repeat(50000 / hard.length));
  assert.ok(performance.now() - before < 500, JSON.stringify(hard));
}

const first = app.indexOf("// Quantizations, from");
const names = app.slice(first, app.indexOf("// -----", first));
const page = new Function(`${names}; return { typeOf, levelOf, filesByLevel, isWeights, parametersOf, roughSize, fits };`)();
for (const [file, type, level] of [
  ["Qwen3-4B-Q4_K_M.gguf", "Q4_K_M", 3],
  ["BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf", "BF16", -1],
  ["Qwen3.8-27B-Fable-5-Coding.IQ4_XS.gguf", "IQ4_XS", 3],
  ["Qwen3.8-27B-IQ3_S-3.23bpw.gguf", "IQ3_S", 4],
  ["gemma-3-4b-it-UD-Q8_K_XL.gguf", "Q8_K_XL", 0],
  ["x-L-TQ2_0-noPLE.gguf", "TQ2_0", 5],
  ["qwen3-0.6b-q8_0.gguf", "Q8_0", 0],
  ["model.gguf", "", -1],
]) assert.deepEqual([page.typeOf(file), page.levelOf(file)], [type, level], file);
assert.deepEqual(["mmproj-F16.gguf", "MTP/mtp-Qwen-Q4_0.gguf", "a-imatrix.gguf", "a-Q4_0.gguf"].map(page.isWeights), [false, false, false, true]);
// The usual type goes before the others of its bits, and what guesses tokens only if there is no other.
const some = ["a-IQ4_XS.gguf", "a-Q4_K_M.gguf", "a-Q8_0-mtp.gguf", "a-IQ3_S-mtp.gguf", "a-IQ3_XS.gguf", "mmproj-Q8_0.gguf"];
assert.deepEqual(page.filesByLevel(some), ["a-Q8_0-mtp.gguf", undefined, undefined, "a-Q4_K_M.gguf", "a-IQ3_XS.gguf", undefined]);
// The parameters of the part for images are not those of the model.
const parameters = (repo, n) => page.parametersOf({ repo, parameters: n });
assert.equal(parameters("a/Qwen4-35B-A3B-GGUF", 27e6), 35e9);
assert.equal(parameters("a/Qwen3-4B-GGUF", 4022468096), 4022468096);
assert.equal(parameters("a/model", null), undefined);
// The real file is of 2497280256 bytes.
const guess = page.roughSize({ repo: "a/Qwen3-4B-GGUF", parameters: 4022468096 }, "Qwen3-4B-Q4_K_M.gguf");
assert.ok(Math.abs(guess / 2497280256 - 1) < 0.05, guess);
assert.deepEqual([page.fits(7, 10), page.fits(9.9, 10), page.fits(11, 10), page.fits(5, null)], [2, 1, 0, undefined]);
console.log("ok");
