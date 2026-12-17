"use strict";
// The chart forms that more than one part of the page uses.

const PHASES = [["analyze_s", "analiza"], ["factor_s", "faktorizacija"], ["solve_s", "rješavanje"]];
const phaseColours = (ours) => [1, 2, 3].map((i) => `var(--${ours ? "ours" : "other"}-${i})`);

const phaseLegend = () => legend([
  ...PHASES.map(([, name], i) => [name, [phaseColours(true)[i], phaseColours(false)[i]]]), ["ssolve u boji, ostali sivo", []]]);

// One solver on one matrix: its time split into phases. longest is the time of the full width.
function timeBar(e, longest) {
  const colours = phaseColours(e.solver.startsWith("ours"));
  return tip.on(h("div", { class: "bar" },
    // 78% leaves room for the number behind the longest bar.
    PHASES.map(([key], i) => h("i", { style: { width: `${(78 * e[key]) / longest}%`, background: colours[i] } })),
    h("b", null, format.time(e.total_s))), `${solverName(e.solver)}, ${format.threads(e.threads)}`, [
    ...PHASES.map(([key, phase], i) => ({ value: format.time(e[key]), label: phase, colour: colours[i] })),
    { value: format.time(e.total_s), label: `ukupno, medijan od ${e.repeats}` },
    { value: `${format.time(e.min_s)} – ${format.time(e.max_s)}`, label: "raspon" },
    ...(e.unstable ? [{ value: "nestabilno", label: "dva prolaza se razlikuju preko 10 %" }] : []),
  ]);
}

// 0 and round steps up to at least `highest`.
function niceTicks(highest, count) {
  const raw = highest / count, size = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * size).find((s) => s >= raw * 0.999);
  const ticks = [0];
  while (ticks[ticks.length - 1] < highest * 0.999) ticks.push(ticks.length * step);
  return ticks;
}

// series: [{name, colour, points: [[threads, y]]}], named at their right ends. ideal(threads) is drawn dashed.
function lineChart(series, { ideal = null, yFormat = format.ratio, label = "", most = 0 } = {}) {
  const longest = Math.max(ideal ? 7 : 0, ...series.map((s) => s.name.length));
  const [width, height, left, right, top, bottom] = [520, 290, 52, 18 + 6.4 * longest, 12, 38];
  const xs = [...new Set(series.flatMap((s) => s.points.map((p) => p[0])))].sort((a, b) => a - b);
  const [xMin, xMax] = [xs[0], xs[xs.length - 1]];
  const highest = Math.max(most, ...series.flatMap((s) => s.points.map((p) => p[1])));
  const ticks = niceTicks(highest, 5), yMax = ticks[ticks.length - 1];
  const x = (v) => left + ((v - xMin) / (xMax - xMin || 1)) * (width - left - right);
  const y = (v) => height - bottom - (v / yMax) * (height - top - bottom);
  const cross = svg("line", { y1: top, y2: height - bottom, stroke: "var(--axis)", visibility: "hidden" });
  const chart = svg("svg", { class: "chart", viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label }, cross);
  const text = (content, attributes) => {
    const element = svg("text", attributes);
    element.textContent = content;
    chart.append(element);
  };
  for (const tick of ticks) {
    chart.append(svg("line", { x1: left, x2: width - right, y1: y(tick), y2: y(tick), stroke: tick ? "var(--grid)" : "var(--axis)" }));
    text(tick ? yFormat(tick) : "0", { x: left - 8, y: y(tick) + 4, "text-anchor": "end" });
  }
  for (const value of xs) text(String(value), { x: x(value), y: height - bottom + 17, "text-anchor": "middle" });
  text("broj niti", { x: (left + width - right) / 2, y: height - 4, "text-anchor": "middle" });
  if (ideal) {
    const inside = xs.filter((v) => ideal(v) <= yMax);
    if (inside.length > 1) {
      chart.append(svg("polyline", { points: inside.map((v) => `${x(v)},${y(ideal(v))}`).join(" "), fill: "none", stroke: "var(--ink-2)",
        "stroke-width": 1.2, "stroke-dasharray": "5 4" }));
    }
  }
  // The names at the ends keep apart from each other.
  const names = series.map((s) => ({ s, at: y(s.points[s.points.length - 1][1]) })).sort((a, b) => a.at - b.at);
  if (ideal && ideal(xMax) <= yMax) names.push({ s: { name: "idealno" }, at: y(ideal(xMax)) });
  names.sort((a, b) => a.at - b.at).forEach((name, i) => { if (i) name.at = Math.max(name.at, names[i - 1].at + 15); });
  names.forEach(({ s, at }) => text(s.name, { x: width - right + 9, y: at + 4, class: s.colour ? "label" : "" }));
  for (const s of series) {
    chart.append(svg("polyline", { points: s.points.map((p) => `${x(p[0])},${y(p[1])}`).join(" "), fill: "none",
      stroke: s.colour, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }),
    ...s.points.map((p) => svg("circle", { cx: x(p[0]), cy: y(p[1]), r: 4, fill: s.colour, stroke: "var(--surface)",
      "stroke-width": 2 })));
  }
  chart.addEventListener("pointermove", (event) => {
    const box = chart.getBoundingClientRect();
    const at = ((event.clientX - box.left) / box.width) * width;
    const nearest = xs.reduce((a, b) => (Math.abs(x(b) - at) < Math.abs(x(a) - at) ? b : a));
    cross.setAttribute("x1", x(nearest));
    cross.setAttribute("x2", x(nearest));
    cross.setAttribute("visibility", "visible");
    tip.show(event, format.threads(nearest), [
      ...series.flatMap((s) => s.points.filter((p) => p[0] === nearest)
        .map((p) => ({ value: yFormat(p[1]), label: s.name, colour: s.colour }))),
      ...(ideal ? [{ value: yFormat(ideal(nearest)), label: "idealno" }] : []),
    ]);
  });
  chart.addEventListener("pointerleave", () => {
    cross.setAttribute("visibility", "hidden");
    tip.hide();
  });
  return chart;
}

// Dots on a scale of powers of ten. rows: [[name, [{value, text, label, colour, ours, open}]]], where open is a dot
// without fill. limit adds a dashed line, tick writes the label of 10^t.
function logDots(rows, { limit = null, tick = format.ten } = {}) {
  const filled = rows.filter(([, list]) => list.length);
  const logs = filled.flatMap(([, list]) => list.map((dot) => Math.log10(dot.value))).concat(limit ? [Math.log10(limit)] : []);
  const lo = Math.floor(Math.min(...logs)), hi = Math.ceil(Math.max(...logs) + 0.01);
  const at = (value) => `${(100 * (Math.log10(value) - lo)) / (hi - lo)}%`;
  const every = hi - lo > 9 ? 2 : 1;
  const ticks = Array.from({ length: hi - lo + 1 }, (_, i) => lo + i).filter((t) => (t - lo) % every === 0);
  const lines = () => [...ticks.map((t) => h("span", { class: "line", style: { left: at(10 ** t) } })),
    limit ? h("span", { class: "limit", style: { left: at(limit) } }) : null];
  return h("div", null, filled.map(([name, list]) => h("div", { class: "dot-row" }, h("span", null, name),
    h("div", { class: "dot-track" }, lines(), [...list].sort((a, b) => Number(a.ours) - Number(b.ours)).map((dot) =>
      tip.on(h("span", { class: `dot${dot.ours ? " ours" : ""}${dot.open ? " open" : ""}`,
        style: { left: at(dot.value), "--dot": dot.colour } }), name, [{ value: dot.text, label: dot.label }]))))),
  h("div", { class: "dot-row", style: { height: "20px" } }, h("span"), h("div", { class: "dot-track" },
    ticks.map((t) => h("span", { class: "tick", style: { left: at(10 ** t) } }, tick(t))))));
}

// A canvas that is sharp on every screen and repaints when its size changes. draw works in CSS pixels. Without a height
// the styles give it.
function sharpCanvas(fixed, draw) {
  const canvas = h("canvas", { class: "smooth", style: fixed ? { height: `${fixed}px` } : {} });
  const paint = () => {
    const width = canvas.clientWidth, height = fixed || canvas.clientHeight, scale = devicePixelRatio || 1;
    if (!width) return;
    if (canvas.width !== Math.round(width * scale)) canvas.width = Math.round(width * scale);
    if (canvas.height !== Math.round(height * scale)) canvas.height = Math.round(height * scale);
    const context = canvas.getContext("2d");
    context.setTransform(scale, 0, 0, scale, 0, 0);
    context.clearRect(0, 0, width, height);
    draw(context, width, height);
  };
  new ResizeObserver(paint).observe(canvas);
  return { canvas, paint };
}

// `count` colours from one role to another, as [red, green, blue]
function ramp(from, to, count) {
  const rgb = (name) => [1, 3, 5].map((i) => parseInt(colour(name).slice(i, i + 2), 16));
  const [a, b] = [rgb(from), rgb(to)];
  return Array.from({ length: count }, (_, i) => a.map((v, k) => Math.round(v + ((b[k] - v) * i) / (count - 1))));
}

// A play button and a slider over 0 .. 1. show(position) draws; seconds is how long a whole run takes.
function player(seconds, show, describe) {
  const slider = h("input", { type: "range", min: 0, max: 1000, value: 1000, "aria-label": "Vrijeme" });
  const button = h("button", { class: "btn", type: "button" }, "Pusti");
  const output = h("output");
  let running = false, position = 1, before = 0;
  const set = (value) => {
    position = value;
    slider.value = Math.round(1000 * value);
    output.textContent = describe(value);
    show(value);
  };
  const stop = () => {
    running = false;
    button.textContent = "Pusti";
  };
  const step = (now) => {
    if (!running || !button.isConnected) return stop();
    set(Math.min(1, position + Math.min(now - before, 100) / (1000 * seconds)));
    before = now;
    return position >= 1 ? stop() : requestAnimationFrame(step);
  };
  button.addEventListener("click", () => {
    if (running) return stop();
    running = true;
    button.textContent = "Pauza";
    if (position >= 1) set(0);
    before = performance.now();
    return requestAnimationFrame(step);
  });
  slider.addEventListener("input", () => {
    stop();
    set(slider.value / 1000);
  });
  output.textContent = describe(1);
  return { element: h("div", { class: "player" }, button, slider, output), repaint: () => set(position) };
}
