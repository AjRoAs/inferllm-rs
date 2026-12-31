// The page of the server. Everything that comes from a model or from Hugging Face is put in the page as
// text, never as HTML.
"use strict";

const $ = (id) => document.getElementById(id);

/** An element with its properties and what goes inside. */
function make(tag, props = {}, ...inside) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...inside.filter((x) => x !== null && x !== undefined));
  return e;
}

/** What the server says when something goes wrong. */
class Refused extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function call(path, body, signal) {
  const headers = {};
  const key = sessionStorage.getItem("key");
  if (key) headers["Authorization"] = `Bearer ${key}`;
  if (body) headers["Content-Type"] = "application/json";
  let answer;
  try {
    answer = await fetch(path, { method: body ? "POST" : "GET", headers, signal, body: body && JSON.stringify(body) });
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new Refused(0, "El servidor no responde. Comprueba que sigue en marcha.");
  }
  if (!answer.ok) {
    const why = await answer.json().catch(() => null);
    throw new Refused(answer.status, why?.error?.message ?? `Error ${answer.status}`);
  }
  return answer;
}

const post = (path, body) => call(path, body).then((r) => r.json());

const SVG = "http://www.w3.org/2000/svg";

function draw(tag, attributes, ...inside) {
  const e = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) e.setAttribute(name, value);
  e.append(...inside);
  return e;
}

/** The figures of index.html, and the names of the models that have each. */
const FAMILIES = [
  ["fish", /dory/i], ["whale", /deepseek/i], ["gem", /gemma/i], ["wind", /mi(ni|s|x)\w*tral|devstral|magistral/i],
  ["knot", /qwen|qwq/i], ["llama", /llama/i],
];

/** The photo of a model, with more grain the more that its quantization loses: `level`, from 0 to 5. */
function photo(name, level = 0) {
  const figure = FAMILIES.find(([, names]) => names.test(name))?.[0] ?? "person";
  const use = draw("use", { href: `#${figure}`, ...(level > 0 && { mask: `url(#grain-${level})` }) });
  return draw("svg", { class: "photo", viewBox: "0 0 100 70", preserveAspectRatio: "xMidYMid slice", "aria-hidden": "true" }, use);
}

const print = (...what) => make("div", { className: "print" }, make("div", { className: "night" }, photo(...what)));

// Quantizations, from the names of the files. tests/page.mjs checks what is from here to the next line of dashes.

/** The prints of a strip: bits of each weight, more or less how much they take, and what is lost. */
const LEVELS = [
  { bits: 8, real: 8.5, best: "Q8_0", loss: "Casi igual que el original" },
  { bits: 6, real: 6.6, best: "Q6_K", loss: "Pérdida muy pequeña" },
  { bits: 5, real: 5.7, best: "Q5_K_M", loss: "Pérdida pequeña" },
  { bits: 4, real: 4.8, best: "Q4_K_M", loss: "Buen equilibrio" },
  { bits: 3, real: 3.8, best: "Q3_K_M", loss: "Pérdida clara" },
  { bits: 2, real: 2.8, best: "Q2_K", loss: "Solo si no cabe otra" },
];
const TYPE = /(?:^|[-_.])((?:BF|F)(?:16|32)|I?Q\d(?:_[A-Z0-9]+)*|TQ\d_\d|MXFP\d(?:_[A-Z0-9]+)*|NVFP4)(?=[-_.])/gi;

const local = (file) => file.split("/").at(-1);

/** The type that the name of a file says, "" if none. */
const typeOf = (file) => [...local(file).matchAll(TYPE)].at(-1)?.[1].toUpperCase() ?? "";

/** Bits of each weight, `undefined` if the name does not say it. */
const bitsOf = (file) => Number(/\d+/.exec(typeOf(file))?.[0]) || undefined;

/** Which print a file is, -1 if none. */
const levelOf = (file) => LEVELS.findIndex((l) => l.bits === bitsOf(file));

/** Without those that are not a model: what sees images, what guesses tokens, and the data to quantize. */
const isWeights = (file) => !/mmproj|imatrix|(^|\/)mtp-/i.test(file);

/** The file for each print of a strip. */
function filesByLevel(files) {
  return LEVELS.map(({ bits, best }) => {
    const all = files.filter((f) => isWeights(f) && bitsOf(f) === bits);
    return all.find((f) => typeOf(f) === best && !/mtp/i.test(f)) ?? all.find((f) => !/mtp/i.test(f)) ?? all[0];
  });
}

/** Parameters of a model. Sometimes the site has those of the part for images: then, what the name says. */
function parametersOf({ repo, parameters }) {
  const named = Number(/(?:^|[-_.])(\d+(?:\.\d+)?)B(?![a-z])/i.exec(repo.split("/")[1])?.[1] ?? 0) * 1e9;
  return !parameters || parameters < named / 2 ? named || undefined : parameters;
}

/** Bytes of a file that has not told them yet, from the parameters. */
function roughSize(model, file) {
  const bits = bitsOf(file);
  const real = LEVELS.find((l) => l.bits === bits)?.real ?? bits;
  return real && parametersOf(model) ? (parametersOf(model) * real) / 8 : undefined;
}

/** Bytes of each token in the cache, for a model that has not told them yet: as others of its size. */
const roughToken = (model) => (parametersOf(model) < 3e9 ? 230e3 : parametersOf(model) < 16e9 ? 3e5 : 5.2e5);

/** 2: it fits, 1: it fits with nothing to spare, 0: it does not. `undefined` if something is not known. */
function fits(needs, total) {
  if (!needs || !total) return undefined;
  return needs <= total * 0.94 ? 2 : needs <= total ? 1 : 0;
}

// ---------------------------------------------------------------- Sizes

function size(bytes) {
  const gib = bytes / 2 ** 30;
  const format = (n) => n.toLocaleString("es", { maximumFractionDigits: 1 });
  return gib >= 1 ? `${format(gib)} GB` : `${format(bytes / 2 ** 20)} MB`;
}

// ---------------------------------------------------------------- Models

let models = [];
let state = { devices: [], downloads: [], defaults: {} };
let shown = "";
let directory = null;
let deleting = null;
let timer = 0;

function trouble(message) {
  $("trouble").textContent = message ?? "";
  $("trouble").hidden = !message;
}

/** Runs what a button asks for, and shows the models again. */
async function act(path, body) {
  try {
    trouble();
    await post(path, body);
  } catch (e) {
    trouble(e.message);
  }
  await refresh();
}

async function refresh() {
  clearTimeout(timer);
  let wait = 10000;
  try {
    state = await (await call("/models")).json();
    $("access").hidden = true;
    models = state.data;
    directory = state.directory;
    const text = JSON.stringify([state, deleting, chosen, writing !== null]);
    if (text !== shown) {
      shown = text;
      show();
    }
    const busy = models.some((m) => m.status.value === "loading") || state.downloads.some((d) => !d.error) || !state.devices.length;
    if (busy) wait = 1000;
  } catch (e) {
    if (e.status === 401) {
      $("access").hidden = false;
      $("panel").open = true;
      trouble(sessionStorage.getItem("key") ? "Esa clave no es la de este servidor." : null);
    } else {
      trouble(e.message);
    }
    shown = "";
    models = [];
    $("models").replaceChildren();
    ready();
  }
  timer = setTimeout(refresh, wait);
}

const short = (id) => local(id).replace(/(-00001-of-\d+)?\.gguf$/, "");
/** The model to talk with, if there are several in memory. */
let chosen = null;
const inMemory = () => models.filter((m) => m.status.value === "loaded");
const loaded = () => inMemory().find((m) => m.id === chosen) ?? inMemory()[0];

function show() {
  const focused = document.activeElement?.id;
  const first = (m) => (m.status.value === "unloaded" ? 1 : 0);
  $("models").replaceChildren(...models.toSorted((a, b) => first(a) - first(b)).map(row), ...state.downloads.map((d) => coming(d, "")));
  if (!models.length && !state.downloads.length) {
    const why = directory
      ? `No hay modelos en ${directory}. Descarga el primero con «Buscar modelos».`
      : "No hay ningún modelo. Arranca el servidor con --models-dir y una carpeta.";
    $("models").append(make("li", { className: "empty" }, why));
  }
  $("coming").replaceChildren(...state.downloads.map((d) => coming(d, "find-")));
  $("coming").hidden = !state.downloads.length;
  $("go").hidden = !directory;
  if ($("device").options.length === 1 && state.devices.length) {
    const cards = state.devices.filter((d) => d.id !== "cpu");
    const both = cards.map((d) => make("option", { value: `${d.id}+cpu` }, `${d.name} y CPU`));
    $("device").append(...state.devices.map((d) => make("option", { value: d.id }, d.name)));
    if (both.length) $("device").append(make("optgroup", { label: "Repartir, si no cabe entero" }, ...both));
    recall("device");
  }
  if (!$("card").options.length && state.devices.length) cards();
  if (view() === "find") pickShown();
  if (focused) $(focused)?.focus();
  ready();
}

function row(m) {
  const status = m.status.value;
  const busy = models.some((x) => x.status.value === "loading");
  const button = (id, text, click, props = {}) =>
    make("button", { id: `${id}:${m.id}`, type: "button", onclick: click, ariaLabel: `${text}: ${m.id}`, ...props }, text);
  const about = { loaded: "En la memoria", loading: "Cargando" }[status] ?? (m.adapter ? `Adaptador, ${size(m.size)}` : size(m.size));
  const buttons = make("div", { className: "row" });
  if (deleting === m.id) {
    buttons.append(
      button("yes", "Borrar", () => ((deleting = null), act("/models/delete", { model: m.id })), { className: "danger" }),
      button("no", "Conservar", () => ((deleting = null), refresh())),
    );
  } else if (status === "loaded") {
    if (inMemory().length > 1) {
      const talk = () => ((chosen = m.id), refresh());
      buttons.append(button("talk", "Usar", talk, { disabled: m === loaded() || writing !== null }));
    }
    buttons.append(button("main", "Sacar", () => act("/models/unload", { model: m.id }), { ariaLabel: `Sacar de la memoria: ${m.id}` }));
  } else if (status === "unloaded") {
    if (!m.adapter) buttons.append(button("main", "Cargar", () => load(m.id), { disabled: busy }));
    if (m.deletable && directory) {
      buttons.append(button("delete", "Borrar", () => ((deleting = m.id), refresh()), { className: "bare" }));
    }
  }
  const failed = m.status.failed ? make("p", { className: "failed" }, `No se pudo cargar: ${m.status.error}`) : null;
  const more = m.meta?.setup ?? (m.adapter ? "Se usa con su modelo: arranca el servidor con --lora." : null);
  return make(
    "li",
    { className: status },
    print(m.id, levelOf(m.id)),
    make("strong", {}, short(m.id)),
    make("p", {}, deleting === m.id ? "Se borrará del disco, sin papelera." : about),
    more && make("p", {}, more),
    failed,
    buttons,
  );
}

function load(model) {
  const body = { model };
  chosen = model;
  if ($("device").value) body.device = $("device").value;
  if ($("quant").value !== "default") body.quant = $("quant").value;
  for (const name of ["context", "loops"]) if ($(name).value !== "") body[name] = Number($(name).value);
  return act("/models/load", body);
}

/** A download: its photo comes out as the file does. `place` tells apart the two lists that have it. */
function coming(d, place) {
  const button = (id, text, click) =>
    make("button", { id: `${place}${id}:${d.id}`, type: "button", ariaLabel: `${text}: ${d.file}`, onclick: click }, text);
  const image = print(`${d.repo} ${d.file}`, levelOf(d.file));
  image.querySelector("svg").style.opacity = 0.12 + 0.88 * (d.done / d.size);
  const part = Math.floor((100 * d.done) / d.size);
  return make(
    "li",
    {},
    image,
    make("strong", {}, short(d.file)),
    make("p", { className: d.error ? "failed" : "" }, d.error ? `Se paró: ${d.error}` : `${size(d.done)} de ${size(d.size)}, ${part} %`),
    make(
      "div",
      { className: "row" },
      d.error ? button("again", "Reanudar", () => act("/models/download", { repo: d.repo, file: d.file })) : null,
      button("cancel", d.error ? "Descartar" : "Cancelar", () => act("/models/cancel", { id: d.id })),
    ),
  );
}

$("access").onsubmit = (e) => {
  e.preventDefault();
  sessionStorage.setItem("key", $("key").value.trim());
  $("key").value = "";
  trouble();
  refresh();
};

// ---------------------------------------------------------------- Finder

/** What the search found, and where its next page starts. */
let found = [];
let next = null;
let asking = 0;
/** Whether to show also the models that the engine cannot read. */
let everything = false;
/** The model and the file that are chosen. */
let pick = null;
/** What each repository says of its files: only for those that were chosen. */
const inside = new Map();

const view = () => (location.hash === "#buscar" && directory && $("access").hidden ? "find" : "talk");

function look() {
  if (document.body.dataset.view === view()) return;
  document.body.dataset.view = view();
  if (view() === "find") {
    if (!asking) search();
    else strips();
    pickShown();
    $("text").focus({ preventScroll: true });
  } else {
    $("message").focus();
  }
}

/** The devices that can tell their memory, once each: a card has a name in every API. */
function cards() {
  const mine = ($("device").value || state.defaults.device).split("+")[0].split("@").at(-1);
  const name = (d) => d.name.replace(/ \([^()]*\)$/, "").replace(/NVIDIA GeForce | Laptop GPU/g, "");
  const all = state.devices.filter((d) => d.memory).sort((a, b) => (b.id === mine) - (a.id === mine));
  const once = all.filter((d, i) => all.findIndex((x) => name(x) === name(d)) === i);
  $("card").replaceChildren(...once.map((d) => make("option", { value: d.id }, `${name(d)}, ${size(d.memory)}`)));
}

const card = () => state.devices.find((d) => d.id === $("card").value);

async function search(more = false) {
  const mine = ++asking;
  const text = $("text").value.trim();
  const lora = adapters();
  $("more").disabled = true;
  if (!more) $("count").textContent = "Buscando";
  try {
    trouble();
    const named = /^(?:https:\/\/huggingface\.co\/)?([\w.-]+\/[\w.-]+)(?:[/?#].*)?$/.exec(text)?.[1];
    let got;
    if (named) {
      const about = await post("/models/files", { repo: named });
      about.problem = about.problem?.replace(/^format: /, "");
      inside.set(named, about);
      got = { models: [{ repo: named, files: about.files.map((f) => f.file), supported: null }], next: null };
    } else {
      const body = { search: text, kind: $("kind").value, sort: $("sort").value };
      if ($("most").value) body.max_parameters = Number($("most").value);
      if (more) body.cursor = next;
      got = await post("/models/search", body);
      // Many of a page can be of no use here: a few more, so that there is something to see.
      for (let i = 0; i < 2 && got.next && !lora && got.models.filter(readable).length < 6 && mine === asking; i++) {
        const after = await post("/models/search", { ...body, cursor: got.next });
        got = { models: [...got.models, ...after.models], next: after.next };
      }
    }
    // Another search has started since.
    if (mine !== asking) return;
    const known = new Set(more ? found.map((m) => m.repo) : []);
    const fresh = got.models.filter((m) => !known.has(m.repo) && known.add(m.repo) && m.files.some(isWeights));
    found = more ? [...found, ...fresh] : fresh;
    next = got.next;
    if (!more) {
      pick = null;
      suggest();
    }
  } catch (e) {
    if (mine !== asking) return;
    if (!more) (found = []), (next = null), (pick = null), pickShown();
    trouble(e.message);
  }
  $("more").hidden = !next;
  $("more").disabled = false;
  strips();
}

/** Chooses the first that can be used. What a file says can rule it out later: then, the next, but not for ever. */
function suggest(tries = 3) {
  const all = found.filter((m) => adapters() || readable(m));
  const model = all.find((m) => filesByLevel(m.files).some((f) => f && fit(m, f))) ?? all[0];
  if (model) choose(model, start(model), tries);
  else pickShown();
}

/** Whether the engine can read a model, as far as it is known. */
const readable = (m) => m.supported !== false && !inside.get(m.repo)?.problem;

const adapters = () => $("kind").value === "adapter";

/** Bytes of a file and of its context, and whether they are measured or a guess. */
function needs(model, file) {
  const about = inside.get(model.repo);
  const exact = about?.files?.find((f) => f.file === file)?.size;
  const token = about?.token_bytes ?? roughToken(model);
  return { file: exact ?? roughSize(model, file), context: token * Number($("room").value || 8192), exact, sure: about?.token_bytes != null };
}

function fit(model, file) {
  const { file: bytes, context } = needs(model, file);
  return fits(bytes && bytes + context, card()?.memory);
}

const FIT = ["no cabe entero", "cabe justo", "cabe"];

/** The file to start with: the best that fits, but not above what is a good balance. */
function start(model) {
  const all = filesByLevel(model.files).filter(Boolean);
  const good = all.filter((f) => bitsOf(f) <= 4);
  return good.find((f) => fit(model, f)) ?? good[0] ?? all.at(-1) ?? model.files.find(isWeights);
}

/** `tries`: how many more to look at if this one cannot be read, when it is not a person who chooses. */
function choose(model, file, tries = 0) {
  pick = { model, file };
  rooms();
  pickShown();
  if (!inside.has(model.repo)) {
    // Its place is taken now, so that it is asked once.
    inside.set(model.repo, null);
    post("/models/files", { repo: model.repo })
      .then((about) => {
        about.problem = about.problem?.replace(/^format: /, "");
        inside.set(model.repo, about);
        if (about.problem && tries && pick?.model === model && !adapters()) suggest(tries - 1);
      })
      .catch((e) => (inside.delete(model.repo), trouble(e.message)))
      .finally(() => (strips(), pickShown()));
  }
}

function pencil() {
  const line = "M24 9C60 2 104 6 113 38C120 72 84 87 52 85C18 83 3 64 6 38C9 16 34 6 72 9";
  const path = draw("path", { d: line, fill: "none", stroke: "#a8432f", "stroke-width": 4, "stroke-linecap": "round", "vector-effect": "non-scaling-stroke" });
  return draw("svg", { class: "pencil", viewBox: "0 0 120 90", preserveAspectRatio: "none", "aria-hidden": "true" }, path);
}

function strip(model) {
  const title = model.repo.split("/")[1].replace(/[-_.]?GGUF$/i, "").replaceAll("_", " ");
  const mine = pick?.model.repo === model.repo;
  const about = inside.get(model.repo);
  const blind = !adapters() && !readable(model);
  const one = (file, level) => {
    if (!file) return make("li", {}, make("span", { className: "frame none" }));
    const how = adapters() ? undefined : fit(model, file);
    const chosen = mine && pick.file === file;
    const label = [title, typeOf(file), needs(model, file).file && size(needs(model, file).file), FIT[how]].filter(Boolean).join(", ");
    const button = make("button", { type: "button", id: `f:${model.repo}:${level}`, className: `frame${how === 0 ? " off" : ""}`, title: label, ariaLabel: label, ariaPressed: chosen });
    button.append(photo(model.repo, level), ...(chosen ? [pencil()] : []));
    button.tabIndex = chosen ? 0 : -1;
    button.onclick = () => {
      choose(model, file);
      strips();
      $(button.id)?.focus({ preventScroll: true });
      if (matchMedia("(max-width: 900px)").matches) $("pick").scrollIntoView({ block: "start" });
    };
    return make("li", {}, button);
  };
  const levels = filesByLevel(model.files);
  const none = !levels.some(Boolean);
  const frames = none ? [one(model.files.find(isWeights), 0)] : levels.map(one);
  // The first that fits, from the one that loses least.
  const best = levels.find((f) => f && fit(model, f));
  const known = levels.some((f) => f && fit(model, f) !== undefined);
  const text = blind ? "No compatible" : adapters() || none ? model.repo.split("/")[0] : best ? `Hasta ${typeOf(best)}` : known ? "No cabe entero" : "Tamaño sin datos";
  const why = about?.problem ? `El motor no puede leerlo: ${about.problem}` : `El motor no tiene la arquitectura ${model.architecture ?? ""}.`;
  return make(
    "div",
    { className: `strip${blind ? " blind" : ""}${mine ? " chosen" : ""}` },
    make("i", { className: "clip" }),
    blind ? make("div", { className: "paper" }, why) : make("ul", { className: "paper" }, ...frames),
    make("p", {}, make("b", { title: model.repo }, title), text),
  );
}

/** Strips to a line of the rope. */
let across = 0;

function strips() {
  const narrow = matchMedia("(max-width: 760px)").matches;
  const wide = $("strips").clientWidth;
  if (!wide) return;
  across = Math.max(1, Math.floor((wide - (narrow ? 58 : 122)) / (narrow ? 92 : 122)));
  const focused = document.activeElement?.id;
  const lines = [];
  // The chosen one stays, also when it turns out that it cannot be read.
  const all = found.filter((m) => everything || adapters() || readable(m) || m.repo === pick?.model.repo);
  const other = found.length - all.length;
  $("count").textContent = !found.length
    ? "No hay nada con ese nombre. Prueba con menos palabras o quita filtros."
    : other ? `${other === 1 ? "Hay otro que" : `Hay otros ${other} que`} este motor no puede leer.` : "";
  $("others").hidden = !other;
  for (let i = 0; i < all.length; i += across) {
    const levels = LEVELS.map(({ bits, loss }) =>
      make("li", { className: pick && bitsOf(pick.file) === bits ? "chosen" : "" }, make("b", {}, `${bits} bits`), make("span", {}, loss)),
    );
    const names = make("ul", { className: "levels" }, ...levels);
    const line = make("div", { className: "line" }, names, ...all.slice(i, i + across).map(strip));
    line.style.setProperty("--across", across);
    lines.push(line);
  }
  $("strips").replaceChildren(...lines);
  if (!$("strips").querySelector('[tabindex="0"]')) {
    const first = $("strips").querySelector("button.frame");
    if (first) first.tabIndex = 0;
  }
  if (focused?.startsWith("f:")) $(focused)?.focus({ preventScroll: true });
}

/** With the keyboard: one stop for all the prints, and the arrows to go from one to another. */
$("strips").onkeydown = (e) => {
  const [side, down] = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key] ?? [];
  const from = document.activeElement.closest(".strip");
  if (side === undefined || !from) return;
  e.preventDefault();
  const all = [...$("strips").querySelectorAll(".strip:not(.blind)")];
  const cells = (one) => [...one.querySelectorAll(".frame")];
  const at = cells(from).indexOf(document.activeElement);
  let to;
  if (down) {
    for (let i = at + down; i >= 0 && i < cells(from).length && !to; i += down) to = cells(from)[i].closest("button");
  } else {
    const there = all[all.indexOf(from) + side];
    to = there && (cells(there)[at]?.closest("button") ?? there.querySelector("button"));
  }
  if (!to) return;
  document.activeElement.tabIndex = -1;
  to.tabIndex = 0;
  to.focus();
};

/** The contexts to choose from: those that the model takes, and the one that the server would use. */
function rooms() {
  const most = pick.model.context || 131072;
  const before = Number($("room").value) || Number($("context").value) || state.defaults.context || 8192;
  const mine = Math.min(before, most);
  const all = [...new Set([2048, 4096, 8192, 16384, 32768, 65536, 131072, mine])].filter((n) => n <= most).sort((a, b) => a - b);
  $("room").replaceChildren(...all.map((n) => make("option", { value: n }, `${n.toLocaleString("es")} tokens`)));
  $("room").value = mine;
}

function pickShown() {
  $("pick").hidden = !pick;
  if (!pick) return;
  const { model, file } = pick;
  const about = inside.get(model.repo);
  const [owner, name] = model.repo.split("/");
  const type = typeOf(file) || local(file);
  const level = levelOf(file);
  const n = (x) => x.toLocaleString("es", { notation: "compact", maximumFractionDigits: 1 });
  $("pick-photo").replaceChildren(make("div", { className: "night" }, photo(model.repo, level)));
  $("pick-name").textContent = name.replace(/[-_.]?GGUF$/i, "").replaceAll("_", " ");
  $("pick-about").textContent = [
    `De ${owner}`,
    model.downloads != null && `${n(model.downloads)} descargas`,
    model.modified && `cambiado el ${new Date(model.modified).toLocaleDateString("es")}`,
  ].filter(Boolean).join(", ");
  $("source").href = `https://huggingface.co/${model.repo}`;

  const files = model.files.filter(isWeights);
  const option = (f) => {
    const bytes = needs(model, f);
    const text = [typeOf(f) || local(f), /mtp/i.test(f) && "con MTP", bytes.file && `${bytes.exact ? "" : "unos "}${size(bytes.file)}`];
    return make("option", { value: f, title: f }, text.filter(Boolean).join(", "));
  };
  $("file").replaceChildren(...files.toSorted((a, b) => (bitsOf(b) ?? 0) - (bitsOf(a) ?? 0)).map(option));
  $("file").value = file;

  const lora = adapters();
  for (const id of ["card-row", "room-row", "bar", "bar-text"]) $(id).hidden = lora || !card();
  const { file: bytes, context, exact, sure } = needs(model, file);
  const device = card();
  const how = lora ? undefined : fit(model, file);
  const total = device?.memory;
  if (bytes && total) {
    const all = Math.max(total, bytes + context);
    $("bar").children[0].style.width = `${(100 * bytes) / all}%`;
    $("bar").children[1].style.width = `${(100 * context) / all}%`;
    $("bar").classList.toggle("over", how === 0);
  }
  $("bar-text").textContent = bytes && total ? `Modelo ${size(bytes)} y contexto ${size(context)}, de ${size(total)}` : "";
  $("bar").ariaLabel = $("bar-text").textContent;

  const where = device?.id === "cpu" ? "en la memoria" : "en tu tarjeta";
  const why = [];
  let verdict = `${type} cabe entero ${where}`;
  if (level >= 0) why.push(`${LEVELS[level].loss}.`);
  if (lora) {
    verdict = "Es de un adaptador LoRA";
    why.splice(0, why.length, "Este motor todavía no los aplica. Si el archivo trae el modelo ya mezclado, sí se puede cargar.");
  } else if (about?.problem) {
    verdict = "Este motor no puede leerlo";
    why.splice(0, why.length, about.problem);
  } else if (how === undefined) {
    verdict = "No se sabe si cabe";
    why.push("Falta el tamaño del modelo o la memoria del dispositivo.");
  } else if (how === 0) {
    verdict = `${type} no cabe entero ${where}`;
    why.push(`Faltan ${size(bytes + context - total)}.`);
    if (device.id !== "cpu") why.push("Puedes repartirlo con la CPU en «Opciones al cargar»: responderá más despacio.");
  } else {
    if (how === 1) verdict = `${type} cabe justo ${where}`;
    why.push(`Sobran ${size(total - bytes - context)}.`);
    if (!loaded() && device.free < bytes + context) why.push(`Otros programas la usan: ahora hay ${size(device.free)} libres.`);
  }
  if (!lora && !about?.problem) {
    if (!exact) why.push("El tamaño es aproximado.");
    else if (!sure) why.push("El contexto es aproximado.");
  }
  $("verdict").textContent = verdict;
  $("why").textContent = why.join(" ");

  const mine = models.find((m) => m.id === local(file));
  const busy = state.downloads.find((d) => !d.error && local(d.file) === local(file));
  const get = $("get");
  get.disabled = Boolean(busy || (mine && (mine.adapter || mine.status.value !== "unloaded")) || (!mine && about?.problem));
  get.className = how === 0 ? "primary weak" : "primary";
  const much = bytes ? `, ${exact ? "" : "unos "}${size(bytes)}` : "";
  get.textContent = busy
    ? `Descargando, ${Math.floor((100 * busy.done) / busy.size)} %`
    : mine
      ? mine.adapter ? "Ya lo tienes" : { loaded: "En la memoria", loading: "Cargando" }[mine.status.value] ?? "Cargar"
      : about?.problem ? "No se puede usar" : `${how === 0 ? "Descargar igual" : "Descargar"}${much}`;
  get.onclick = async () => {
    if (mine) {
      location.hash = "";
      await load(mine.id);
    } else {
      get.disabled = true;
      await act("/models/download", { repo: model.repo, file });
      pickShown();
    }
  };
}

$("search").onsubmit = (e) => (e.preventDefault(), search());
for (const id of ["kind", "most", "sort"]) $(id).onchange = () => search();
$("more").onclick = () => search(true);
$("others").onclick = () => ((everything = true), strips());
$("file").onchange = () => (choose(pick.model, $("file").value), strips());
for (const id of ["card", "room"]) $(id).onchange = () => (strips(), pickShown());
window.addEventListener("hashchange", look);
new ResizeObserver(() => view() === "find" && strips()).observe($("finder"));

// ---------------------------------------------------------------- Conversation

/** What the model is told: only its answers, without what it thought. */
let messages = [];
let writing = null;
let asked = null;
/** Tokens of the context that the conversation takes. */
let used = 0;

/** Follows the model that there is: whether one can write, and what its template takes. */
async function ready() {
  const model = loaded();
  const next = models.find((m) => m.status.value === "loading");
  const now = !$("access").hidden ? "locked" : model ? "loaded" : next ? "loading" : "unloaded";
  look();
  $("name").textContent = model || next ? short((model ?? next).id) : "Modelos";
  $("send").disabled = !model || writing !== null;
  gauge();
  // A first message with no answer is not kept in `messages`, but what happened has to be seen.
  const empty = !messages.length && !writing && !$("log").querySelector("article");
  $("clear").hidden = empty;
  if (empty) welcome(now);
  const id = model && model.id + model.meta.setup;
  if (id === asked) return;
  asked = id;
  $("think-row").hidden = true;
  if (model) {
    const props = await call(`/props?model=${encodeURIComponent(model.id)}`).then((r) => r.json(), () => ({}));
    $("think-row").hidden = !props.chat_template?.includes("enable_thinking");
  }
}

/** How much of the context is used. The server stops a text that fills it. */
function gauge() {
  const all = loaded()?.meta?.n_ctx;
  const part = all ? Math.min(used / all, 1) : 0;
  const n = (x) => x.toLocaleString("es");
  $("gauge").style.setProperty("--used", `${part * 100}%`);
  $("gauge").ariaValueMax = all ?? 0;
  $("gauge").ariaValueNow = all ? Math.min(used, all) : 0;
  $("used").textContent = !all ? "" : `${n(used)} de ${n(all)} tokens${part > 0.85 ? ". Casi lleno: empieza de nuevo" : ""}`;
}

function welcome(now) {
  const [title, text] = {
    locked: ["Este servidor pide una clave", "Escríbela arriba para entrar."],
    loading: ["Cargando el modelo", "Los pesos pasan a la memoria. Uno grande tarda un rato."],
    loaded: ["Escribe el primer mensaje", "La conversación no se guarda: si recargas la página, se pierde."],
    unloaded: ["Carga un modelo para empezar", "Pulsa «Cargar» en uno de los de arriba. Si ya no caben más en la memoria, sale el que lleva más tiempo sin usarse."],
  }[now];
  const there = $("log").firstElementChild;
  if (there?.className === "welcome" && there.firstElementChild.textContent === title) return;
  $("log").replaceChildren(make("div", { className: "welcome" }, make("h2", {}, title), make("p", {}, text)));
}

// Markdown, the part that models write: headings, lists, tables, code, **bold** and *emphasis*. The rest, and
// what is still half written, stays as it came. tests/page.mjs checks what is from here to the next line of dashes.

const HEADING = /^ {0,3}(#{1,6}) +(.+)$/;
const RULE = /^ {0,3}([-*_])(?: *\1){2,} *$/;
const ITEM = /^(\s*)([-*+]|\d{1,9}[.)]) +(.*)$/;
const UNDER = /^ *\|?(?: *:?-+:? *\|)+(?: *:?-+:?)? *$/;
/** Lists inside lists. Deeper ones stay at this level: a text can ask for any depth. */
const DEEPEST = 8;

function inline(text) {
  const parts = text.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*|(?<![\w*])\*[^*\s](?:[^*\n]*[^*\s])?\*(?![\w*]))/);
  return parts.map((s, i) => {
    if (i % 2 === 0) return s;
    if (s[0] === "`") return make("code", {}, s.slice(1, -1));
    return s[1] === "*" ? make("strong", {}, ...inline(s.slice(2, -2))) : make("em", {}, ...inline(s.slice(1, -1)));
  });
}

/** The list that starts at line `i`, and the line after it. */
function list(lines, i) {
  const open = [];
  for (; i < lines.length; i++) {
    const item = ITEM.exec(lines[i]);
    if (item) {
      const deep = item[1].length;
      const tag = /\d/.test(item[2]) ? "ol" : "ul";
      while (open.length > 1 && deep < open.at(-1).deep) open.pop();
      let top = open.at(-1);
      const inside = top && deep > top.deep + 1 && open.length < DEEPEST;
      const other = top && !inside && top.tag !== tag;
      if (other && open.length === 1) break;
      if (!top || inside || other) {
        const parent = inside ? top.list.lastElementChild : top?.parent;
        if (other) open.pop();
        top = { deep, tag, parent, list: make(tag, tag === "ol" ? { start: parseInt(item[2]) } : {}) };
        parent?.append(top.list);
        open.push(top);
      }
      top.list.append(make("li", {}, ...inline(item[3])));
    } else if (/^\s+\S/.test(lines[i])) {
      open.at(-1).list.lastElementChild.append("\n", ...inline(lines[i].trim()));
    } else if (lines[i].trim() || !/^\s+\S/.test(lines[i + 1] ?? "") && !ITEM.test(lines[i + 1] ?? "")) {
      break;
    }
  }
  return [open[0].list, i];
}

function table(lines, i) {
  const cells = (line, tag) =>
    make("tr", {}, ...line.trim().replace(/^\||\|$/g, "").split("|").map((c) => make(tag, {}, ...inline(c.trim()))));
  const head = make("thead", {}, cells(lines[i], "th"));
  const rows = make("tbody");
  for (i += 2; i < lines.length && lines[i].includes("|"); i++) rows.append(cells(lines[i], "td"));
  return [make("div", { className: "table", tabIndex: 0 }, make("table", {}, head, rows)), i];
}

function blocks(text) {
  const lines = text.split("\n");
  const out = [];
  let plain = [];
  const flush = () => {
    if (plain.length) out.push(make("p", {}, ...inline(plain.join("\n"))));
    plain = [];
  };
  for (let i = 0; i < lines.length; ) {
    const heading = HEADING.exec(lines[i]);
    const rule = RULE.test(lines[i]);
    const grid = lines[i].includes("|") && UNDER.test(lines[i + 1] ?? "");
    if (heading || rule || grid || ITEM.test(lines[i]) || !lines[i].trim()) flush();
    else {
      plain.push(lines[i++]);
      continue;
    }
    if (heading) out.push(make(`h${Math.min(heading[1].length + 2, 6)}`, {}, ...inline(heading[2])));
    else if (rule) out.push(make("hr"));
    else if (grid || lines[i].trim()) {
      const [block, next] = (grid ? table : list)(lines, i);
      out.push(block);
      i = next;
      continue;
    }
    i++;
  }
  flush();
  return out;
}

function formatted(text) {
  // Between the texts: the spaces before a ```, the code, and the spaces before the ``` that ends it.
  const parts = text.split(/^([ \t]*)```/m);
  const out = [];
  for (let i = 0; i < parts.length; i += 4) {
    out.push(...blocks(i ? parts[i].replace(/^`*[ \t]*\n?/, "") : parts[i]));
    if (i + 2 >= parts.length) break;
    const code = parts[i + 2].split("\n").slice(1);
    const shift = parts[i + 1].length;
    const lines = code.map((l) => (l.slice(0, shift).trim() ? l : l.slice(shift)));
    out.push(make("pre", {}, make("code", {}, lines.join("\n").replace(/\n$/, ""))));
  }
  return out;
}

// ---------------------------------------------------------------- Answers

/** What a text has inside <think>, and after it. `open`: the prompt had already opened it. */
function split(text, open) {
  if (!open && !text.trimStart().startsWith("<think>")) return ["", text, false];
  const rest = open ? text : text.trimStart().slice("<think>".length);
  const end = rest.indexOf("</think>");
  return end < 0 ? [rest, "", true] : [rest.slice(0, end), rest.slice(end + "</think>".length).trimStart(), false];
}

/** The parts of an answer that comes little by little. */
async function* events(answer) {
  const reader = answer.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    const lines = (rest + value).split("\n\n");
    rest = lines.pop();
    for (const line of lines) {
      const data = line.replace(/^data: /, "");
      if (data !== "[DONE]") yield JSON.parse(data);
    }
  }
}

function options() {
  const out = { model: loaded()?.id };
  for (const name of ["temperature", "top_p", "max_tokens"]) if ($(name).value !== "") out[name] = Number($(name).value);
  if (!$("think-row").hidden) out.chat_template_kwargs = { enable_thinking: $("think").checked };
  const system = $("system").value.trim();
  out.messages = [...(system ? [{ role: "system", content: system }] : []), ...messages];
  return out;
}

async function answer() {
  const log = $("log");
  const thought = make("details", { className: "thought", hidden: true }, make("summary", {}, "Pensando"), make("p"));
  const body = make("div", { className: "body" });
  const about = make("p", { className: "about" });
  log.append(make("article", { className: "model" }, thought, body, about));
  let text = "", open = false, pieces = 0, usage = null, first = 0, finish = null, frame = 0;
  const paint = () => {
    frame = 0;
    const [inside, after, thinking] = split(text, open);
    const low = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
    thought.hidden = !inside.trim();
    thought.firstElementChild.textContent = thinking ? "Pensando" : "Lo que pensó";
    thought.lastElementChild.textContent = inside.trim();
    body.replaceChildren(...formatted(after));
    if (pieces) about.textContent = `${thinking ? "Pensando" : "Escribiendo"}, ${pieces.toLocaleString("es")} tokens`;
    gauge();
    if (low) log.scrollTop = log.scrollHeight;
  };
  const start = performance.now();
  const before = used;
  let end;
  writing = new AbortController();
  busy(true);
  about.textContent = "Leyendo";
  try {
    const request = options();
    const ask = (path) => call(path, request, writing.signal).then((r) => r.json());
    const [{ prompt }, { input_tokens: read }] = await Promise.all([
      ask("/apply-template"),
      ask("/v1/chat/completions/input_tokens"),
    ]);
    open = prompt.trimEnd().endsWith("<think>");
    const extra = { stream: true, stream_options: { include_usage: true } };
    const got = await call("/v1/chat/completions", { ...request, ...extra }, writing.signal);
    for await (const event of events(got)) {
      if (event.error) throw new Refused(500, event.error.message);
      usage = event.usage ?? usage;
      const choice = event.choices[0];
      finish = choice?.finish_reason ?? finish;
      if (choice?.delta?.content) {
        first ||= performance.now();
        pieces += 1;
        used = read + pieces;
        text += choice.delta.content;
        frame ||= requestAnimationFrame(paint);
      }
    }
    if (usage) used = usage.prompt_tokens + usage.completion_tokens;
    const seconds = (performance.now() - first) / 1000;
    const speed = first && usage?.completion_tokens > 1 ? (usage.completion_tokens - 1) / seconds : 0;
    const wait = ((first || performance.now()) - start) / 1000;
    const n = (x) => x.toLocaleString("es", { maximumFractionDigits: 1 });
    end = `${n(usage?.completion_tokens ?? 0)} tokens a ${n(speed)} por segundo, el primero en ${n(wait)} s`;
    if (finish === "length") end += ". Cortado: llegó al máximo de tokens.";
  } catch (e) {
    end = e.name === "AbortError" ? "Parado" : e.message;
    about.classList.toggle("failed", e.name !== "AbortError");
  }
  cancelAnimationFrame(frame);
  paint();
  about.textContent = end;
  const said = split(text, open)[1];
  if (said) {
    messages.push({ role: "assistant", content: said });
  } else {
    // Two messages of a person in a row are an error in many templates.
    const last = messages.pop();
    used = before;
    if (!$("message").value) $("message").value = last.content;
  }
  writing = null;
  busy(false);
  refresh();
}

function busy(is) {
  $("stop").hidden = !is;
  $("send").hidden = is;
  $("clear").disabled = is;
  if (!is) $("message").focus();
}

$("talk").onsubmit = (e) => {
  e.preventDefault();
  const text = $("message").value.trim();
  if (!text || writing || !loaded()) return;
  $("message").value = "";
  if (!messages.length) $("log").replaceChildren();
  $("clear").hidden = false;
  messages.push({ role: "user", content: text });
  $("log").append(make("article", { className: "person" }, make("div", { className: "text" }, text)));
  $("log").scrollTop = $("log").scrollHeight;
  answer();
};

$("message").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("talk").requestSubmit();
  }
};

$("stop").onclick = () => writing?.abort();

$("clear").onclick = () => {
  messages = [];
  used = 0;
  $("log").replaceChildren();
  ready();
  $("message").focus();
};

// ---------------------------------------------------------------- What is remembered

const KEPT = ["device", "quant", "context", "loops", "system", "temperature", "top_p", "max_tokens"];

/** Says that there are options that are not the ones of the server, also when they are folded. */
function mark() {
  const changed = $("device").value || $("quant").value !== "default" || $("context").value || $("loops").value;
  $("choices").textContent = changed ? "Opciones al cargar (cambiadas)" : "Opciones al cargar";
}

function recall(id) {
  const kept = localStorage.getItem(id);
  if (kept === null) return;
  const before = $(id).value;
  $(id).value = kept;
  // A device that is no longer there.
  if ($(id).tagName === "SELECT" && $(id).selectedIndex < 0) $(id).value = before;
  mark();
}

for (const id of KEPT) {
  recall(id);
  $(id).onchange = () => (localStorage.setItem(id, $(id).value), mark());
}

// On a phone the conversation goes first.
if (matchMedia("(max-width: 760px)").matches) $("panel").open = false;
window.addEventListener("focus", refresh);
refresh();
