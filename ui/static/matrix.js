"use strict";
// Matrice: what the solver does inside one matrix. The data is from apps/cholesky_view.cpp, which also explains
// its fields.

(() => {
  const ORDERINGS = { natural: "bez uređivanja", "minimum-degree": "minimalni stepen", "nested-dissection": "nested dissection" };
  const TASKS = ["cijeli frontovi", "sastavljanje fronta", "kolone faktora L", "množenje pločica"];
  const threadColour = (thread) => `s${(thread % 8) + 1}`;

  // ---------- the three pictures ----------

  const cellOf = (cells, row, col) => cells.charCodeAt((row * (row + 1)) / 2 + col) - 48;

  // Paints a lower triangle of blocks, and its mirror image if symmetric. colourOf(row, col, level) gives a
  // colour, or null for an empty block.
  function paintCells(canvas, grid, cells, symmetric, colourOf) {
    canvas.width = canvas.height = grid;
    const context = canvas.getContext("2d"), image = context.createImageData(grid, grid);
    const put = (row, col, c) => image.data.set([...c, 255], 4 * (row * grid + col));
    for (let row = 0; row < grid; ++row) {
      for (let col = 0; col <= row; ++col) {
        const level = cellOf(cells, row, col), c = level ? colourOf(row, col, level) : null;
        if (!c) continue;
        put(row, col, c);
        if (symmetric) put(col, row, c);
      }
    }
    context.putImageData(image, 0, 0);
  }

  function picture(view, cells, title, text, symmetric, isFill = () => false) {
    const canvas = h("canvas", { class: "square", role: "img", "aria-label": title });
    const entries = ramp("ramp-lo", "ramp-hi", 9), fill = ramp("fill-lo", "fill-hi", 9);
    paintCells(canvas, view.grid, cells, symmetric, (row, col, level) => (isFill(row, col) ? fill : entries)[level - 1]);
    const side = view.n / view.grid;
    canvas.addEventListener("pointermove", (event) => {
      const box = canvas.getBoundingClientRect();
      const at = (from, length) => Math.max(0, Math.min(view.grid - 1, Math.floor((from / length) * view.grid)));
      const row = at(event.clientY - box.top, box.height), col = at(event.clientX - box.left, box.width);
      const inside = symmetric || col <= row;
      const level = inside ? cellOf(cells, Math.max(row, col), Math.min(row, col)) : 0;
      const range = (block) => `${format.number(Math.floor(block * side) + 1)} – ${format.number(Math.ceil((block + 1) * side))}`;
      const amount = level === 0 ? "prazno" : level === 9 ? "skoro puno"
        : `oko ${format.short(Math.max(1, Math.round((side * side) ** ((level - 0.5) / 8))))} nenula`;
      tip.show(event, level && isFill(Math.max(row, col), Math.min(row, col)) ? "popunjavanje" : "",
        [{ value: amount }, { value: range(row), label: "redovi" }, { value: range(col), label: "kolone" }]);
    });
    canvas.addEventListener("pointerleave", tip.hide);
    return h("figure", null, h("figcaption", null, h("h3", null, title), h("span", null, text)), canvas);
  }

  const pictureLegend = () => h("div", { class: "legend" },
    h("span", null, h("i", { class: "ramp entries" }), "nenule, od jedne do punog bloka"),
    h("span", null, h("i", { class: "ramp fill" }), "popunjavanje: nule matrice koje u L postaju nenule"));

  function pictures(view) {
    const used = view.orderings.find((o) => o.name === view.ordering);
    return h("div", { class: "pictures" },
      picture(view, view.a, "Matrica A", "Redovi u redoslijedu iz fajla.", true),
      picture(view, view.ordered, "Ista matrica, uređena", `Redoslijed eliminacije: ${ORDERINGS[view.ordering]}.`, true),
      picture(view, view.factor, "Faktor L", `${format.short(used.nnz_l)} nenula, ${
        format.digits3(used.nnz_l / ((view.nnz + view.n) / 2))}× više nego u donjem trouglu A.`, false,
      (row, col) => cellOf(view.ordered, row, col) === 0));
  }

  // ---------- orderings ----------

  function orderingBars(view) {
    const part = (key, title, unit) => {
      const most = Math.max(...view.orderings.map((o) => o[key]));
      return h("div", { class: "card" }, h("h3", null, title),
        view.orderings.map((o) => {
          const used = o.name === view.ordering;
          const bar = h("div", { class: "bar" },
            h("i", { style: { width: `${(72 * o[key]) / most}%`, background: `var(--${used ? "ours-2" : "other-1"})` } }),
            h("b", null, format.short(o[key])));
          tip.on(bar, ORDERINGS[o.name], [{ value: format.short(o[key]), label: unit }]);
          return h("div", { class: `bar-row${used ? " ours" : ""}` },
            h("div", { class: "name" }, ORDERINGS[o.name], used ? h("small", null, "solver je izabrao ovaj") : null), bar);
        }));
    };
    return h("div", { class: "pair" }, part("nnz_l", "Nenule u L (memorija)", "nenula u L"),
      part("flops", "Operacije faktorizacije (vrijeme)", "operacija"));
  }

  // ---------- the threads at work ----------

  // Spans by unit, when each unit is done, and how deep it lies in the tree.
  function prepare(view) {
    const units = view.units.map(([first, own, end, parent, work]) =>
      ({ first, own, end, parent, work, depth: 0, spans: [], start: Infinity, done: 0 }));
    for (const [thread, unit, kind, start, duration] of view.trace.spans) {
      const u = units[unit];
      u.spans.push({ thread, kind, start, end: start + duration });
      u.start = Math.min(u.start, start);
      u.done = Math.max(u.done, start + duration);
    }
    let depth = 0;
    for (const u of units) {  // parents come first
      if (u.parent >= 0) {
        const up = units[u.parent];
        u.depth = up.depth + 1;
        // Too short to be recorded: it was done before its parent began.
        if (!u.spans.length) u.start = u.done = Number.isFinite(up.start) ? up.start : 0;
      } else if (!u.spans.length) {
        u.start = u.done = 0;
      }
      depth = Math.max(depth, u.depth);
    }
    return { units, levels: depth + 1 };
  }

  function threadWork(view) {
    const { trace } = view, { units, levels } = prepare(view);
    const order = [...Array(trace.threads).keys()];
    const colours = order.map((thread) => colour(threadColour(thread)));
    const [idle, ink, surface] = [colour("grid"), colour("ink"), colour("surface")];
    let now = trace.seconds, hovered = null;

    // The tree, root on top. The width of a box is the columns of its subtree, as in the picture of L below it.
    const boxes = [];
    const tree = sharpCanvas(Math.max(120, Math.min(260, 14 * levels)), (context, width, height) => {
      const row = height / levels;
      boxes.length = 0;
      for (const u of units) {
        const x = (width * u.first) / view.n, w = Math.max(1, (width * (u.end - u.first)) / view.n - (u.end - u.first < view.n ? 1 : 0));
        const y = u.depth * row, tall = row - (row > 5 ? 2 : row > 3 ? 1 : 0);
        boxes.push({ u, x, y, w, tall });
        context.fillStyle = idle;
        context.fillRect(x, y, w, tall);
        const shares = order.map(() => 0);
        for (const span of u.spans) shares[span.thread] += Math.max(0, Math.min(now, span.end) - span.start);
        const total = shares.reduce((a, b) => a + b, 0);
        let from = x;
        shares.forEach((share, thread) => {
          if (!share) return;
          context.fillStyle = colours[thread];
          context.fillRect(from, y, (w * share) / total, tall);
          from += (w * share) / total;
        });
        if (u === hovered) {
          context.strokeStyle = ink;
          context.lineWidth = 2;
          context.strokeRect(x + 1, y + 1, Math.max(1, w - 2), tall - 2);
        }
      }
    });

    // L, in colour where it is already computed.
    const factor = h("canvas", { class: "square", role: "img", "aria-label": "Faktor L dok nastaje" });
    const doneAt = new Float64Array(view.grid);
    for (const u of units) {
      const last = Math.min(view.grid - 1, Math.floor(((u.end - 1) * view.grid) / view.n));
      for (let c = Math.floor((u.own * view.grid) / view.n); c <= last; ++c) doneAt[c] = Math.max(doneAt[c], u.done);
    }
    const entries = ramp("ramp-lo", "ramp-hi", 9), fill = ramp("fill-lo", "fill-hi", 9), waiting = ramp("grid", "axis", 9);
    let shownColumns = "";
    const paintFactor = () => {
      const done = Array.from(doneAt, (time) => (time <= now ? 1 : 0)), key = done.join("");
      if (key === shownColumns) return;
      shownColumns = key;
      paintCells(factor, view.grid, view.factor, false, (row, col, level) =>
        (done[col] ? (cellOf(view.ordered, row, col) === 0 ? fill : entries) : waiting)[level - 1]);
    };

    // One row per thread.
    const [left, high, gap] = [44, 24, 8];
    const bars = [];
    const lanes = sharpCanvas(order.length * (high + gap) + 22, (context, width, height) => {
      const scale = (width - left - 4) / trace.seconds;
      context.font = "12px system-ui, sans-serif";
      context.textBaseline = "middle";
      bars.length = 0;
      for (const thread of order) {
        const y = thread * (high + gap);
        context.fillStyle = colour("ink-2");
        context.fillText(`nit ${thread + 1}`, 0, y + high / 2);
        context.fillStyle = idle;
        context.fillRect(left, y + high - 1, width - left - 4, 1);
      }
      units.forEach((u) => u.spans.forEach((span) => {
        const shared = span.kind !== 0, tall = shared ? high * 0.55 : high;
        const y = span.thread * (high + gap) + (high - tall) / 2, x = left + span.start * scale;
        const w = Math.max(1, (span.end - span.start) * scale - 0.5);
        bars.push({ u, span, x, y, w, tall });
        context.globalAlpha = span.start > now ? 0.18 : 1;
        context.fillStyle = colours[span.thread];
        context.fillRect(x, y, w, tall);
        if (u === hovered) {
          context.globalAlpha = 1;
          context.fillStyle = ink;
          context.fillRect(x, y + tall, w, 2);
        }
      }));
      context.globalAlpha = 1;
      context.fillStyle = colour("ink-2");
      context.fillText("0", left, height - 8);
      const end = format.time(trace.seconds);
      context.fillText(end, width - 4 - context.measureText(end).width, height - 8);
      if (now < trace.seconds) {
        const x = left + now * scale;
        context.fillStyle = surface;
        context.fillRect(x - 2, 0, 5, height - 18);
        context.fillStyle = ink;
        context.fillRect(x, 0, 1.5, height - 18);
      }
    });

    const describeUnit = (u) => [
      { value: `${format.number(u.own + 1)} – ${format.number(u.end)}`, label: "kolone" },
      { value: format.short(u.work), label: "operacija" },
      ...order.map((thread) => [thread, u.spans.filter((s) => s.thread === thread).reduce((sum, s) => sum + s.end - s.start, 0)])
        .filter(([, time]) => time > 0)
        .map(([thread, time]) => ({ value: format.time(time), label: `nit ${thread + 1}`, colour: colours[thread] })),
    ];
    const hover = (canvas, list, describe) => {
      const set = (u) => {
        if (u === hovered) return;
        hovered = u;
        tree.paint();
        lanes.paint();
      };
      canvas.addEventListener("pointermove", (event) => {
        const box = canvas.getBoundingClientRect(), x = event.clientX - box.left, y = event.clientY - box.top;
        const found = list.findLast((b) => x >= b.x - 1 && x <= b.x + b.w + 1 && y >= b.y - 2 && y <= b.y + b.tall + 2);
        set(found ? found.u : null);
        if (found) tip.show(event, ...describe(found));
        else tip.hide();
      });
      canvas.addEventListener("pointerleave", () => {
        set(null);
        tip.hide();
      });
    };
    const unitName = (u) => (u.own === u.first ? "podstablo, jedan zadatak" : "veliki front");
    hover(tree.canvas, boxes, ({ u }) => [unitName(u), describeUnit(u)]);
    hover(lanes.canvas, bars, ({ u, span }) => [`nit ${span.thread + 1}, ${TASKS[span.kind]}`, [
      { value: format.time(span.end - span.start), label: "trajanje", colour: colours[span.thread] },
      { value: `${format.number(u.own + 1)} – ${format.number(u.end)}`, label: "kolone" }]]);

    const play = player(9, (position) => {
      now = position * trace.seconds;
      tree.paint();
      lanes.paint();
      paintFactor();
    }, (position) => `${format.time(position * trace.seconds)} od ${format.time(trace.seconds)}`);
    paintFactor();

    const together = units.some((u) => u.spans.some((span) => span.kind !== 0));
    const share = trace.busy.reduce((a, b) => a + b, 0) / (trace.threads * trace.seconds);
    return h("div", null, play.element,
      h("div", { class: "play-grid" },
        h("div", null,
          h("h3", null, "Stablo zadataka i faktor L"),
          h("p", { class: "note small" }, "Kutija je dio matrice, široka koliko ima kolona. Počinje tek kad se završe sve ispod nje."),
          tree.canvas, h("div", { style: { height: "8px" } }), factor),
        h("div", null,
          h("h3", null, "Šta radi koja nit"),
          legend([...order.map((thread) => [`nit ${thread + 1}`, `var(--${threadColour(thread)})`]),
            ...(together ? [["cijeli zadatak", "var(--ink-2)"], ["dio velikog fronta, niti rade zajedno", "var(--ink-2)", "thin"]] : [])]),
          lanes.canvas,
          h("h3", { class: "after" }, `Niti su zauzete ${format.percent(share)} vremena`),
          order.map((thread) => h("div", { class: "busy-row" }, h("span", null, `nit ${thread + 1}`),
            h("div", { class: "meter" }, h("i", { style: {
              width: `${(100 * trace.busy[thread]) / trace.seconds}%`, background: `var(--${threadColour(thread)})` } })),
            h("span", null, format.percent(trace.busy[thread] / trace.seconds)))),
          h("p", { class: "note small after" },
            `Snimak jedne stvarne faktorizacije na procesoru ${trace.cpu}. Mala podstabla su nezavisna, pa svaka nit radi svoje. `
            + (together ? "Pri vrhu ostane malo frontova, ali su veliki, pa ih niti dijele na pločice."
              : "Pri vrhu ostane premalo posla za sve niti, pa neke čekaju.")))));
  }

  // ---------- the page ----------

  function facts(view) {
    const used = view.orderings.find((o) => o.name === view.ordering);
    const known = P08.data.facts[view.matrix] || {};
    const about = known.page ? h("a", { href: known.page, target: "_blank", rel: "noreferrer" }, known.kind) : known.kind;
    return h("div", { class: "tiles" },
      tile("Matrica", format.number(view.n), h("span", null, `redova, ${view.complex ? "kompleksna" : "realna"}`, about ? ", " : "", about || "")),
      tile("Nenule u A", format.short(view.nnz), `od ${view.row_nnz[0]} do ${format.number(view.row_nnz[1])} po redu`),
      tile("Nenule u L", format.short(used.nnz_l), `${format.short(view.factor_bytes / 2 ** 20)} MB u memoriji`),
      tile("Faktorizacija", view.kind === "simple" ? "red po red" : "po blokovima",
        view.kind === "simple" ? "L je vrlo rijedak, pa se blokovi ne isplate" : `${format.number(view.supernodes)} gustih blokova`));
  }

  async function show(place, name) {
    let view;
    try {
      view = await loadView(name);
    } catch (error) {
      place.replaceChildren(h("p", { class: "problem" }, error.message));
      return;
    }
    if (P08.state.matrix !== name) return;  // another one was picked meanwhile
    if (!view) {
      place.replaceChildren(h("p", { class: "note" }, "Za ovu matricu još nema prikaza. Pravi ga komanda ",
        h("code", null, `./run.sh prikaz --matrices ${name}`)));
      return;
    }
    const smaller = view.vertices < 0.9 * view.n;
    place.replaceChildren(facts(view),
      h("h2", null, "Od matrice do faktora"),
      h("p", { class: "note" }, "Solver prvo promijeni redoslijed redova, pa tek onda računa. Svaki kvadratić je blok od "
        + `${format.number(Math.ceil(view.n / view.grid))} × ${format.number(Math.ceil(view.n / view.grid))} elemenata. L je nacrtan po gustim blokovima, u kojima ima i poneka nula.`),
      pictureLegend(), pictures(view),
      h("h2", null, "Koliko vrijedi dobar redoslijed"),
      h("p", { class: "note" }, "Isti sistem, isto rješenje, a posao zavisi samo od redoslijeda eliminacije."
        + (smaller ? ` Uređuje se ${format.number(view.vertices)} čvorova umjesto ${format.number(view.n)} redova, jer mnogi redovi imaju istu strukturu.` : "")),
      orderingBars(view),
      h("h2", null, "Kako niti dijele posao"),
      view.kind === "simple" ? h("p", { class: "note" }, "Za ovu matricu solver inače bira faktorizaciju red po red na jednoj niti, jer je "
        + "posla premalo za dijeljenje. Ovdje se vidi kako bi je niti podijelile po blokovima.") : "",
      view.trace ? threadWork(view) : h("p", { class: "note" }, "Faktor ove matrice ne staje u memoriju računara na kojem je napravljen prikaz, pa snimka nema."));
  }

  P08.tabs.push({
    id: "matrice", title: "Matrice", filters: [],
    render(root, m) {
      const measured = m ? m.matrices.map((matrix) => matrix.name) : [];
      const drawn = P08.data.machines.flatMap((other) => other.views).map((file) => file.replace(/^(poisson2d|poisson3d|point27)-/, "$1:"));
      const names = [...new Set([...measured, ...drawn])];
      if (!names.length) return root.append(h("p", { class: "note" }, "Još nema nijedne matrice."));
      const { state } = P08;
      if (!names.includes(state.matrix)) state.matrix = names.find(viewSource) || names[0];
      const place = h("div", null, h("p", { class: "note" }, "Učitavanje…"));
      root.append(h("div", { class: "chips", role: "group", "aria-label": "Matrica" }, names.map((name) =>
        h("button", { type: "button", "aria-pressed": String(name === state.matrix), onclick: () => P08.open("matrice", name) },
          name.startsWith("poisson2d:") ? `mreža ${name.slice(10)}×${name.slice(10)}` : name))), place);
      return show(place, state.matrix);
    },
  });
})();
