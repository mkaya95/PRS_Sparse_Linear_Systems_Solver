"use strict";
// What every part of the page uses: building elements, numbers in Bosnian, the tooltip, and the data.

const P08 = { tabs: [], state: { machine: null, threads: null, matrix: null } };

// h("p", {class: "note"}, "text", child): text always becomes a text node, never markup.
function h(tag, props, ...children) {
  const element = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith("on")) element.addEventListener(key.slice(2), value);
    else if (key === "style") for (const [name, v] of Object.entries(value)) element.style.setProperty(name, v);
    else element.setAttribute(key, value === true ? "" : value);
  }
  element.append(...children.flat().filter((child) => child !== null && child !== undefined && child !== false));
  return element;
}

function svg(tag, attributes, ...children) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes || {})) element.setAttribute(key, value);
  element.append(...children.flat());
  return element;
}

const colour = (name) => getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim();

// ---------- numbers ----------

const format = {
  // 1234567.8 -> "1.234.567,8"
  number(value, digits = 0) {
    const [whole, part] = Math.abs(value).toFixed(digits).split(".");
    return (value < 0 ? "−" : "") + whole.replace(/\B(?=(\d{3})+$)/g, ".") + (part ? "," + part : "");
  },
  digits3(value) {
    return format.number(value, value >= 100 ? 0 : value >= 10 ? 1 : 2);
  },
  time(seconds) {
    if (seconds >= 1) return `${format.digits3(seconds)} s`;
    if (seconds >= 1e-3) return `${format.digits3(seconds * 1e3)} ms`;
    return `${format.digits3(seconds * 1e6)} µs`;
  },
  short(value) {
    for (const [size, name] of [[1e12, "bil."], [1e9, "mlrd."], [1e6, "mil."]]) {
      if (value >= size) return `${format.digits3(value / size)} ${name}`;
    }
    return format.number(value);
  },
  bytes(value) {
    const large = value >= 2 ** 30;
    return `${format.digits3(value / (large ? 2 ** 30 : 2 ** 20))} ${large ? "GB" : "MB"}`;
  },
  ratio: (value) => `${format.digits3(value)}×`,
  percent: (share) => `${format.number(100 * share)} %`,
  // 2.6e-16 -> "2,6·10⁻¹⁶"
  power(value) {
    if (!(value > 0)) return value === 0 ? "0" : "nije broj";
    const exponent = Math.floor(Math.log10(value));
    return `${format.number(value / 10 ** exponent, 1)}·${format.ten(exponent)}`;
  },
  ten: (exponent) => `10${String(exponent).replace(/./g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c] || "⁻")}`,
  threads: (count) => (count === 1 ? "1 nit" : `${count} niti`),
};
const solverName = (solver) => ({ "ours-cholesky": "ssolve", "ours-cg": "ssolve CG", "ours-cg-ic0": "ssolve CG, IC(0)", "ours-cg-bj": "ssolve CG, blok IC(0)" }[solver]
  || (P08.data.labels[solver] || solver).replace(/^Eigen /, ""));
const shortName = (solver) => solverName(solver).replace(/ \(.*/, "");
// Only the library: "CHOLMOD" for every way of calling CHOLMOD.
const libraryName = (solver) => ({ cholmod: "CHOLMOD", pardiso: "PARDISO", simplicial: "SimplicialLLT", ldlt: "SimplicialLDLT" }[
  solver.split("-")[1]] || shortName(solver));
// poisson2d:255 is a mesh that cholesky_view makes itself. Its file is called poisson2d-255.
const matrixName = (file) => file.replace(/^(poisson2d|poisson3d|point27)-/, "$1:");
const fileName = (matrix) => matrix.replace(":", "-");

// ---------- tooltip ----------

const tip = {
  // rows: [{value, label, colour}]
  show(event, title, rows) {
    const box = document.getElementById("tip");
    box.replaceChildren(
      title ? h("div", { class: "title" }, title) : "",
      ...rows.map((row) => h("div", { class: "row" },
        row.colour ? h("i", { class: "swatch line", style: { background: row.colour } }) : null,
        h("b", null, row.value), h("span", null, row.label || ""))));
    box.hidden = false;
    let { clientX: x, clientY: y } = event;
    if (x === undefined) {  // keyboard focus
      const place = event.target.getBoundingClientRect();
      [x, y] = [place.left + place.width / 2, place.bottom];
    }
    const { width, height } = box.getBoundingClientRect();
    box.style.left = `${Math.max(8, Math.min(x + 14, innerWidth - width - 8))}px`;
    box.style.top = `${y + 18 + height > innerHeight ? Math.max(8, y - height - 12) : y + 18}px`;
  },
  hide() {
    document.getElementById("tip").hidden = true;
  },
  // The same tooltip for the mouse and the keyboard.
  on(element, title, rows) {
    const show = (event) => tip.show(event, title, rows);
    element.tabIndex = 0;
    element.addEventListener("pointermove", show);
    element.addEventListener("focus", show);
    element.addEventListener("pointerleave", tip.hide);
    element.addEventListener("blur", tip.hide);
    return element;
  },
};

// ---------- shared pieces ----------

// items: [[name, value, remark]]
const figures = (items) => h("dl", { class: "figures" }, items.filter(Boolean).map(([name, value, remark]) =>
  h("div", null, h("dt", null, name), h("dd", null, value, remark ? h("small", null, remark) : null))));

// columns: [[title, isNumber]], rows: lists of text
function table(columns, rows, title = "Tabela") {
  return h("details", { class: "table" }, h("summary", null, title), h("div", { class: "scroll" }, h("table", null,
    h("thead", null, h("tr", null, columns.map(([name, number]) => h("th", { class: number ? "num" : null }, name)))),
    h("tbody", null, rows.map((row) => h("tr", null,
      row.map((cell, i) => h("td", { class: columns[i][1] ? "num" : null }, cell))))))));
}

// items: [[name, colour or list of colours, shape]]
function legend(items) {
  return h("div", { class: "legend" }, items.map(([name, colours, shape]) => h("span", null,
    (shape === "dash" ? [null] : [].concat(colours)).map((c) =>
      h("i", { class: `swatch ${shape || ""}`, style: c ? { background: c } : {} })), name)));
}

// options: [[value, text]]
function choice(options, selected, change, label) {
  return h("div", { class: "choice", role: "group", "aria-label": label }, options.map(([value, text]) =>
    h("button", { type: "button", "aria-pressed": String(value === selected), onclick: () => change(value) }, text)));
}

// ---------- data ----------

async function getJson(address, options) {
  const response = await fetch(address, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || `Server je odgovorio ${response.status}`);
  return body;
}

// In the exported file everything is already inside the page (ui/server.py --izvoz).
const isSaved = () => window.P08_SAVED !== undefined;

async function loadData() {
  P08.data = isSaved() ? window.P08_SAVED.data : await getJson("api/data");
  P08.views = {};
  const { state, data } = P08;
  if (!data.machines.some((m) => m.name === state.machine)) {
    const best = [...data.machines].sort((a, b) => b.matrices.length - a.matrices.length)[0];
    state.machine = best ? best.name : null;
    state.threads = null;
  }
}

const machine = () => P08.data.machines.find((m) => m.name === P08.state.machine);
const entry = (m, matrix, solver, threads) =>
  m.entries.find((e) => e.matrix === matrix && e.solver === solver && e.threads === threads);
const solved = (e) => e !== undefined && e.status === "ok";
const threadCounts = (m) => [...new Set(m.entries.filter((e) => e.solver === "ours-cholesky").map((e) => e.threads))]
  .sort((a, b) => a - b);

// Threads to show: the ones picked, else the count with which we are the fastest on the most matrices.
function shownThreads(m) {
  const counts = threadCounts(m);
  if (counts.includes(P08.state.threads)) return P08.state.threads;
  const wins = new Map(counts.map((count) => [count, 0]));
  for (const { name } of m.matrices) {
    const done = counts.map((count) => entry(m, name, "ours-cholesky", count)).filter(solved);
    if (!done.length) continue;
    const first = done.reduce((a, b) => (b.total_s < a.total_s ? b : a));
    wins.set(first.threads, wins.get(first.threads) + 1);
  }
  return counts.reduce((a, b) => (wins.get(b) >= wins.get(a) ? b : a), counts[0] || 1);
}

// Where the view of a matrix is: at the chosen machine, or at another one that has it.
function viewSource(name) {
  const file = fileName(name);
  const from = [machine(), ...P08.data.machines].find((m) => m && m.views.includes(file));
  return from ? { machine: from.name, file } : null;
}
async function loadView(name) {
  const source = viewSource(name);
  if (!source) return null;
  const key = `${source.machine}/${source.file}`;
  if (!P08.views[key]) {
    P08.views[key] = isSaved() ? window.P08_SAVED.views[key]
      : await getJson(`api/view?machine=${encodeURIComponent(source.machine)}&matrix=${encodeURIComponent(source.file)}`);
  }
  return P08.views[key];
}
