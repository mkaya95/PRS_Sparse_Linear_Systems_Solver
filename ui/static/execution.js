"use strict";
// One recorded factorization (apps/cholesky_view.cpp): which thread computes which part of the matrix, and when. The
// same colour is the same thread in the graph of the matrix, in the factor L, in the tree of tasks and in the lanes.

(() => {
  const TASKS = ["cijeli blok", "sastavljanje bloka", "kolone faktora L", "množenje pločica"];
  const WAITING = -1, SHARED = -2;
  const PICTURES = [["graph", "Graf matrice"], ["factor", "Faktor L"], ["tree", "Stablo zadataka"]];
  let shown = "graph";

  // The tasks of a recording. Times are shares of the whole, from 0 to 1.
  function unitsOf(run) {
    const units = run.units.map(([first, own, end, parent, work]) =>
      ({ first, own, end, parent, work, depth: 0, spans: [], start: Infinity, done: 0, thread: WAITING }));
    for (const [thread, unit, kind, start, length] of run.spans) {
      const u = units[unit];
      u.spans.push({ thread, kind, start: start / 1e5, end: (start + length) / 1e5 });
      u.start = Math.min(u.start, start / 1e5);
      u.done = Math.max(u.done, (start + length) / 1e5);
    }
    for (const u of units) {  // parents come first
      const up = units[u.parent];
      if (up) u.depth = up.depth + 1;
      if (!u.spans.length) {  // too short to be recorded: it was done before its parent began
        u.start = u.done = up && Number.isFinite(up.start) ? up.start : 0;
        continue;
      }
      const shares = Array(run.threads).fill(0);
      for (const span of u.spans) shares[span.thread] += span.end - span.start;
      const most = Math.max(...shares), all = shares.reduce((a, b) => a + b, 0);
      u.thread = most >= 0.7 * all ? shares.indexOf(most) : SHARED;
      u.shares = shares;
    }
    return units;
  }

  // The unit of a column of L. Every column belongs to exactly one.
  function finder(units) {
    const sorted = [...units].sort((a, b) => a.own - b.own);
    return (column) => {
      let [low, high] = [0, sorted.length - 1];
      while (low < high) {
        const middle = (low + high + 1) >> 1;
        if (sorted[middle].own <= column) low = middle;
        else high = middle - 1;
      }
      return sorted[low];
    };
  }

  // ---------- the three pictures ----------
  // Each has paint(context, width, height, look) and at(x, y), the unit under a point. look has the time, the colours
  // and what the pointer is on.

  function graphPicture(view, find) {
    const { vertices, edges } = view.graph;
    const unit = vertices.map(([, , , column]) => find(column));
    const tall = Math.max(1, ...vertices.map((v) => v[1])), most = Math.max(...vertices.map((v) => v[2]));
    let places = [];
    return {
      paint(context, width, height, look) {
        const scale = Math.min((width - 16) / 1000, (height - 16) / tall);
        const [left, top] = [(width - 1000 * scale) / 2, (height - tall * scale) / 2];
        places = vertices.map(([x, y]) => [left + x * scale, top + y * scale]);
        const lines = new Map();
        edges.forEach((list, a) => list.forEach((b) => {
          const c = unit[a] === unit[b] || look.of(unit[a]) === look.of(unit[b]) ? look.of(unit[a]) : look.waiting;
          if (!lines.has(c)) lines.set(c, []);
          lines.get(c).push(a, b);
        }));
        context.lineWidth = 1;
        for (const c of [look.waiting, ...[...lines.keys()].filter((key) => key !== look.waiting)]) {
          if (!lines.has(c)) continue;
          const list = lines.get(c);
          context.strokeStyle = c;
          context.globalAlpha = c === look.waiting ? 1 : 0.55;
          context.beginPath();
          for (let k = 0; k < list.length; k += 2) {
            context.moveTo(...places[list[k]]);
            context.lineTo(...places[list[k + 1]]);
          }
          context.stroke();
        }
        context.globalAlpha = 1;
        const base = vertices.length > 2500 ? 1 : 1.4;
        vertices.forEach(([, , rows], v) => {
          const u = unit[v], chosen = look.isActive(u) || u === look.hovered;
          context.fillStyle = look.of(u);
          context.beginPath();
          context.arc(...places[v], base + 2 * Math.sqrt(rows / most) + (chosen ? 1.5 : 0), 0, 2 * Math.PI);
          context.fill();
        });
      },
      at(x, y) {
        let best = null, nearest = 144;
        places.forEach(([px, py], v) => {
          const distance = (px - x) ** 2 + (py - y) ** 2;
          if (distance < nearest) [best, nearest] = [unit[v], distance];
        });
        return best;
      },
    };
  }

  function factorPicture(view, find) {
    const { grid, n } = view, canvas = h("canvas", { width: grid, height: grid }), context = canvas.getContext("2d");
    const unit = Array.from({ length: grid }, (_, c) => find(Math.min(n - 1, Math.floor(((c + 0.5) * n) / grid))));
    let box = null;
    return {
      paint(target, width, height, look) {
        const image = context.createImageData(grid, grid);
        const rgb = (c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16));
        const paper = rgb(colour("surface"));
        unit.forEach((u, col) => {
          const full = rgb(look.of(u));
          for (let row = col; row < grid; ++row) {
            const level = view.factor.charCodeAt((row * (row + 1)) / 2 + col) - 48;
            if (!level) continue;
            const part = 0.4 + level / 15;
            image.data.set([...full.map((v, k) => part * v + (1 - part) * paper[k]), 255], 4 * (row * grid + col));
          }
        });
        context.putImageData(image, 0, 0);
        const size = Math.min(width, height) - 2;
        box = [(width - size) / 2, (height - size) / 2, size];
        target.imageSmoothingEnabled = false;
        target.drawImage(canvas, box[0], box[1], size, size);
        target.strokeStyle = colour("border");
        target.lineWidth = 1;
        target.strokeRect(box[0] - 0.5, box[1] - 0.5, size + 1, size + 1);
        if (look.hovered) {
          const [x0, x1] = [look.hovered.own, look.hovered.end].map((c) => box[0] + (c * size) / n);
          target.strokeStyle = look.ink;
          target.lineWidth = 1.5;
          target.strokeRect(x0, box[1] + (look.hovered.own * size) / n, Math.max(2, x1 - x0), size - (look.hovered.own * size) / n);
        }
      },
      at(x, y) {
        if (!box) return null;
        const [col, row] = [(x - box[0]) / box[2], (y - box[1]) / box[2]];
        return col >= 0 && col < 1 && row >= col && row < 1 ? find(Math.floor(col * n)) : null;
      },
    };
  }

  function treePicture(view, units) {
    const levels = 1 + Math.max(...units.map((u) => u.depth));
    let boxes = [];
    return {
      paint(context, width, height, look) {
        const row = Math.min(34, height / levels), top = (height - row * levels) / 2;
        boxes = units.map((u) => {
          const x = (width * u.first) / view.n, full = (width * (u.end - u.first)) / view.n;
          return { u, x, y: top + u.depth * row, w: Math.max(1, full - (full > 3 ? 1 : 0)), tall: row - (row > 5 ? 2 : row > 3 ? 1 : 0) };
        });
        for (const { u, x, y, w, tall } of boxes) {
          context.fillStyle = look.waiting;
          context.fillRect(x, y, w, tall);
          const shares = look.colours.map(() => 0);
          for (const span of u.spans) shares[span.thread] += Math.max(0, Math.min(look.now, span.end) - span.start);
          const all = shares.reduce((a, b) => a + b, 0);
          let from = x;
          shares.forEach((share, thread) => {
            if (!share) return;
            context.fillStyle = look.thread(thread);
            context.fillRect(from, y, (w * share) / all, tall);
            from += (w * share) / all;
          });
          if (u === look.hovered) {
            context.strokeStyle = look.ink;
            context.lineWidth = 1.5;
            context.strokeRect(x, y, Math.max(1, w), tall);
          }
        }
      },
      at(x, y) {
        const found = boxes.findLast((b) => x >= b.x - 1 && x <= b.x + b.w + 1 && y >= b.y - 1 && y <= b.y + b.tall + 1);
        return found ? found.u : null;
      },
    };
  }

  // ---------- pictures and lanes together ----------

  function replay(view, run) {
    const units = unitsOf(run), find = finder(units), order = [...Array(run.threads).keys()];
    const colours = order.map((thread) => colour(`t${(thread % 8) + 1}`));
    const look = {
      now: 1, hovered: null, focus: null, colours, ink: colour("ink"), waiting: colour("grid"),
      thread: (thread) => (look.focus === null || look.focus === thread ? colours[thread] : look.waiting),
      of(u) {
        if (look.now < 1 ? u.start > look.now : false) return look.waiting;
        if (u.thread === SHARED) return look.focus === null ? look.ink : look.waiting;
        return u.thread === WAITING ? colour("axis") : look.thread(u.thread);
      },
      isActive: (u) => look.now < 1 && u.start <= look.now && u.done > look.now,
    };
    const pictures = {
      graph: view.graph && view.graph.vertices.length ? graphPicture(view, find) : null,
      factor: factorPicture(view, find), tree: treePicture(view, units),
    };
    const stage = sharpCanvas(0, (context, width, height) => pictures[shown].paint(context, width, height, look));

    // How many threads work, in each of 240 parts of the time.
    const PARTS = 240, active = new Float64Array(PARTS);
    for (const u of units) {
      for (const { start, end } of u.spans) {
        for (let k = Math.floor(start * PARTS); k < Math.min(PARTS, end * PARTS); ++k) {
          active[k] += Math.min(end * PARTS, k + 1) - Math.max(start * PARTS, k);
        }
      }
    }

    const [left, top, high, gap, above] = [48, 8, Math.max(13, Math.min(24, 170 / run.threads)), 6, 62];
    const bars = [];
    const lanes = sharpCanvas(top + above + order.length * (high + gap) + 24, (context, width, height) => {
      const wide = width - left - 2, x = (share) => left + share * wide;
      context.font = '12px "Segoe UI Variable Text", "Segoe UI", system-ui, sans-serif';
      context.textBaseline = "middle";
      const ink2 = colour("ink-2"), tall = above - 18;
      context.fillStyle = ink2;
      context.textAlign = "right";
      context.fillText(String(run.threads), left - 10, top);
      context.fillText("0", left - 10, top + tall);
      context.textAlign = "left";
      context.fillStyle = look.waiting;
      context.fillRect(left, top, wide, 1);
      context.fillStyle = colour("accent");
      active.forEach((count, k) => {
        context.globalAlpha = (k + 0.5) / PARTS > look.now ? 0.15 : 0.45;
        const size = (tall * Math.min(run.threads, count)) / run.threads;
        context.fillRect(x(k / PARTS), top + tall - size, wide / PARTS + 0.5, size);
      });
      context.globalAlpha = 1;
      context.fillStyle = colour("axis");
      context.fillRect(left, top + tall, wide, 1);

      bars.length = 0;
      for (const thread of order) {
        const y = top + above + thread * (high + gap);
        context.fillStyle = look.focus === thread ? look.ink : ink2;
        context.fillText(`nit ${thread + 1}`, 0, y + high / 2);
        context.fillStyle = look.waiting;
        context.fillRect(left, y + high - 1, wide, 1);
      }
      for (const u of units) {
        for (const span of u.spans) {
          const size = span.kind !== 0 ? high * 0.5 : high;
          const y = top + above + span.thread * (high + gap) + (high - size) / 2, w = Math.max(1, (span.end - span.start) * wide - 0.5);
          bars.push({ u, span, x: x(span.start), y, w, tall: size });
          context.globalAlpha = span.start > look.now ? 0.15 : 1;
          context.fillStyle = look.thread(span.thread);
          context.fillRect(x(span.start), y, w, size);
          if (u === look.hovered) {
            context.globalAlpha = 1;
            context.fillStyle = look.ink;
            context.fillRect(x(span.start), y + size, w, 2);
          }
        }
      }
      context.globalAlpha = 1;
      context.fillStyle = ink2;
      context.fillText("0", left, height - 9);
      context.textAlign = "right";
      context.fillText(format.time(run.seconds), width - 2, height - 9);
      context.textAlign = "left";
      if (look.now < 1) {
        context.fillStyle = look.ink;
        context.fillRect(x(look.now), 0, 1.5, height - 20);
      }
    });

    const repaint = () => {
      stage.paint();
      lanes.paint();
    };
    const describe = (u) => [
      { value: `${format.number(u.own + 1)} – ${format.number(u.end)}`, label: "kolone faktora L" },
      { value: format.short(u.work), label: "operacija" },
      ...(u.shares || []).map((share, thread) => ({ share, thread })).filter(({ share }) => share > 0)
        .map(({ share, thread }) => ({ value: format.time(share * run.seconds), label: `nit ${thread + 1}`, colour: colours[thread] })),
    ];
    const point = (canvas, event) => {
      const box = canvas.getBoundingClientRect();
      return [event.clientX - box.left, event.clientY - box.top];
    };
    const select = (u, focus) => {
      if (u === look.hovered && focus === look.focus) return;
      look.hovered = u;
      look.focus = focus;
      repaint();
    };
    const leave = () => {
      select(null, null);
      tip.hide();
    };
    stage.canvas.addEventListener("pointermove", (event) => {
      const u = pictures[shown].at(...point(stage.canvas, event));
      select(u, null);
      if (u) tip.show(event, u.own === u.first ? "podstablo, jedan zadatak" : "blok pri vrhu stabla", describe(u));
      else tip.hide();
    });
    lanes.canvas.addEventListener("pointermove", (event) => {
      const [x, y] = point(lanes.canvas, event), lane = Math.floor((y - top - above) / (high + gap));
      if (x < left && lane >= 0 && lane < run.threads) {
        select(null, lane);
        return tip.show(event, `nit ${lane + 1}`, [{ value: format.percent(run.busy[lane] / run.seconds), label: "vremena radi", colour: colours[lane] }]);
      }
      if (y < top + above - 10 && x >= left) {
        const share = Math.max(0, Math.min(0.999, (x - left) / (lanes.canvas.clientWidth - left - 2)));
        select(null, null);
        return tip.show(event, format.time(share * run.seconds), [{ value: format.number(active[Math.floor(share * PARTS)], 1), label: `od ${run.threads} niti radi` }]);
      }
      const found = bars.findLast((b) => x >= b.x - 1 && x <= b.x + b.w + 1 && y >= b.y - 2 && y <= b.y + b.tall + 2);
      select(found ? found.u : null, null);
      if (!found) return tip.hide();
      return tip.show(event, `nit ${found.span.thread + 1}, ${TASKS[found.span.kind]}`, [
        { value: format.time((found.span.end - found.span.start) * run.seconds), label: "trajanje", colour: colours[found.span.thread] },
        { value: `${format.number(found.u.own + 1)} – ${format.number(found.u.end)}`, label: "kolone faktora L" }]);
    });
    stage.canvas.addEventListener("pointerleave", leave);
    lanes.canvas.addEventListener("pointerleave", leave);

    const play = player(9, (position) => {
      look.now = position;
      repaint();
    }, (position) => `${format.time(position * run.seconds)} od ${format.time(run.seconds)}`);

    const TEXTS = {
      graph: () => `Čvor je ${view.graph.vertices.length < view.vertices ? "grupa susjednih redova" : "red"} matrice, a veza nenula. `
        + "Boja je nit koja je taj dio izračunala."
        + (view.graph.alone ? ` ${format.number(view.graph.alone)} redova bez veza nije nacrtano.` : ""),
      factor: () => "Nenule faktora L, u boji niti koja je izračunala tu kolonu.",
      tree: () => "Zadatak je širok koliko ima kolona u L. Počinje tek kad se završe svi ispod njega.",
    };
    const pick = h("div"), text = h("p", { class: "note small" });
    const choose = (value) => {
      shown = pictures[value] ? value : "factor";
      pick.replaceChildren(choice(PICTURES.filter(([key]) => pictures[key]), shown, choose, "Slika"));
      text.textContent = TEXTS[shown]();
      stage.canvas.setAttribute("aria-label", PICTURES.find(([key]) => key === shown)[1]);
      stage.paint();
    };
    stage.canvas.setAttribute("role", "img");
    choose(shown);
    const together = units.some((u) => u.thread === SHARED);
    return h("div", null, play.element, h("div", { class: "sides" },
      h("div", null, h("div", { class: "filters" }, pick), h("div", { class: "stage" }, stage.canvas), text),
      h("div", null,
        h("h3", null, "Aktivne niti i njihovi zadaci"),
        h("p", { class: "note small" }, "Gore je koliko niti radi u svakom trenutku, a ispod šta radi koja nit."),
        h("div", { style: { margin: "12px 0" } }, lanes.canvas),
        legend([["cijeli zadatak", "var(--ink-2)"],
          ...(units.some((u) => u.spans.some((span) => span.kind !== 0)) ? [["dio velikog bloka, niti rade zajedno", "var(--ink-2)", "thin"]] : []),
          ...(together ? [["na slici lijevo: radilo više niti", "var(--ink)", "dot"]] : [])]))));
  }

  // ---------- where the time of the threads goes ----------

  function shares(view, chosen) {
    const one = view.runs.find((r) => r.threads === 1);
    if (!one || view.runs.length < 2) return null;
    const sum = (list) => list.reduce((a, b) => a + b, 0), work = sum(one.busy);
    const part = (share, name, style, kind) => tip.on(h("i", { class: kind || null, style: { width: `${100 * share}%`, ...style } },
      share >= 0.08 ? h("span", null, format.percent(share)) : null), name, [{ value: format.percent(share), label: "vremena svih niti" }]);
    return h("div", null,
      h("h3", null, "Na šta niti troše vrijeme"),
      h("p", { class: "small" }, "Cijela traka je broj niti puta trajanje faktorizacije. Plavi dio je ujedno efikasnost."),
      h("div", { class: "shares" }, view.runs.flatMap((run) => {
        const all = run.threads * run.seconds, busy = Math.min(1, sum(run.busy) / all), useful = Math.min(busy, work / all);
        return [h("span", { style: run === chosen ? { "font-weight": 600 } : {} }, format.threads(run.threads)), h("div", { class: "bar" },
          part(useful, "koristan rad", { background: "var(--accent)" }),
          busy - useful > 0.004 ? part(busy - useful, "isti posao traje duže", { background: "var(--s2)" }) : null,
          1 - busy > 0.004 ? part(1 - busy, "čekanje", {}, "idle") : null)];
      })),
      legend([["koristan rad", "var(--accent)"],
        ["isti posao traje duže, jer niti dijele memoriju, a takt pada", "var(--s2)"], ["čekanje", "var(--axis)"]]));
  }

  function limits(view, run) {
    const used = view.orderings.find((o) => o.name === view.ordering), one = view.runs.find((r) => r.threads === 1);
    if (!used || !used.chain_fronts) return null;
    const blocks = used.work / used.chain_fronts, tiles = used.work / used.chain_tiles;
    return h("div", null,
      h("h3", null, "Koliko najviše može ubrzati"),
      h("p", { class: "small", style: { "margin-bottom": "12px" } },
        "Ukupan posao podijeljen najdužim lancem koraka koji čekaju jedan na drugi. Više od toga ne može nijedan broj niti."),
      figures([["Samo nezavisni blokovi", format.ratio(blocks)],
        tiles > 1.05 * blocks ? ["Uz velike blokove u pločicama", format.ratio(tiles)] : null,
        one && run.threads > 1
          ? [`Postignuto, ${format.threads(run.threads)}`, format.ratio(one.seconds / run.seconds), "samo faktorizacija"] : null]));
  }

  // The recording with `threads` threads, or with the most there is.
  P08.execution = (view, threads) => {
    const run = view.runs.find((r) => r.threads === threads) || view.runs[view.runs.length - 1];
    return [replay(view, run), h("div", { class: "sides", style: { "margin-top": "36px" } }, shares(view, run), limits(view, run))];
  };
})();
