"use strict";
// Rezultati: all matrices of one machine in one table, and how the speed-up depends on the amount of work.

(() => {
  const sorting = { key: null, down: true };
  const isEmpty = (value) => value === undefined || value === null;

  function rowsOf(m, threads) {
    return m.matrices.map((matrix) => {
      const ours = (count) => entry(m, matrix.name, "ours-cholesky", count);
      const one = ours(1), now = ours(threads), versus = solved(now) ? now.versus : null;
      const row = { name: matrix.name, n: matrix.n, nnz: matrix.nnz, one: solved(one) ? one : null, now: solved(now) ? now : null,
        gains: new Map(), ratio: versus && versus.ratio, other: versus && entry(m, matrix.name, versus.solver, versus.threads),
        reason: now && !solved(now) ? P08.data.statuses[now.status] || now.status : "" };
      for (const count of threadCounts(m)) {
        if (count > 1 && row.one && solved(ours(count))) row.gains.set(count, one.total_s / ours(count).total_s);
      }
      return row;
    });
  }

  // [title, the value to sort by, its text, the number of threads if it is a speed-up]
  function columnsOf(m, threads) {
    const text = (value, show) => (r) => (isEmpty(value(r)) ? "" : show(value(r)));
    const column = (title, value, show) => [title, value, text(value, show)];
    return [
      ["Matrica", (r) => r.name, (r) => r.name],
      column("Redova", (r) => r.n, format.number), column("Nenula", (r) => r.nnz, format.short),
      ["1 nit", (r) => r.one?.total_s, (r) => (r.one ? format.time(r.one.total_s) : r.reason)],
      ...(threads > 1 ? [column(format.threads(threads), (r) => r.now?.total_s, format.time)] : []),
      ...threadCounts(m).filter((count) => count > 1).map((count) => [...column(`S(${count})`, (r) => r.gains.get(count), format.ratio), count]),
      ["Najbrži drugi", (r) => r.other?.total_s, (r) => (r.other ? `${shortName(r.other.solver)}, ${format.time(r.other.total_s)}` : "")],
      column("Odnos", (r) => r.ratio, format.ratio), column("Rezidual", (r) => r.now?.rel_residual, format.power),
    ];
  }

  function overview(m, threads, refresh) {
    const columns = columnsOf(m, threads), rows = rowsOf(m, threads), by = columns.find(([title]) => title === sorting.key);
    if (by) {
      rows.sort((a, b) => {
        const [x, y] = [by[1](a), by[1](b)];
        if (isEmpty(x) || isEmpty(y)) return isEmpty(x) - isEmpty(y);
        return (typeof x === "string" ? y.localeCompare(x) : y - x) * (sorting.down ? 1 : -1);
      });
    }
    const head = ([title], i) => h("th", { class: i ? "num" : null, "aria-sort": title === sorting.key ? (sorting.down ? "descending" : "ascending") : null },
      h("button", { type: "button", onclick: () => {
        sorting.down = sorting.key === title ? !sorting.down : i > 0;
        sorting.key = title;
        refresh();
      } }, title));
    const cell = (r) => ([, value, text, count], i) => {
      if (!i) return h("td", null, h("a", { href: `#matrice/${encodeURIComponent(r.name)}` }, r.name));
      // The efficiency is the strength of the colour.
      const share = count && value(r) ? Math.min(1, value(r) / count) : 0;
      return h("td", { class: `num${count ? " gain" : ""}`,
        style: share ? { background: `color-mix(in srgb, var(--accent) ${Math.round(45 * share)}%, transparent)` } : {} }, text(r));
    };
    return h("div", { class: "scroll" }, h("table", { class: "all-matrices" }, h("thead", null, h("tr", null, columns.map(head))),
      h("tbody", null, rows.map((r) => h("tr", null, columns.map(cell(r)))))));
  }

  // Every matrix as a dot: the operations of its factorization and its speed-up.
  function workChart(m, threads) {
    const dots = rowsOf(m, threads).filter((r) => r.gains.has(threads) && r.now.flops > 0)
      .map((r) => ({ name: r.name, work: r.now.flops, gain: r.gains.get(threads) }));
    if (dots.length < 3) return null;
    const [width, height, left, right, top, bottom] = [900, 340, 52, 90, 14, 42];
    const logs = dots.map((d) => Math.log10(d.work)), lo = Math.floor(Math.min(...logs)), hi = Math.ceil(Math.max(...logs) + 0.01);
    const ticks = niceTicks(Math.max(...dots.map((d) => d.gain), 2), 4), most = ticks[ticks.length - 1];
    const x = (v) => left + ((Math.log10(v) - lo) / (hi - lo)) * (width - left - right);
    const y = (v) => height - bottom - (v / most) * (height - top - bottom);
    const chart = svg("svg", { class: "chart", viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Ubrzanje prema broju operacija" });
    const text = (content, attributes) => {
      const element = svg("text", attributes);
      element.textContent = content;
      chart.append(element);
    };
    for (const tick of ticks) {
      chart.append(svg("line", { x1: left, x2: width - right, y1: y(tick), y2: y(tick), stroke: tick ? "var(--grid)" : "var(--axis)" }));
      text(tick ? format.ratio(tick) : "0", { x: left - 8, y: y(tick) + 4, "text-anchor": "end" });
    }
    for (let power = lo; power <= hi; ++power) text(format.ten(power), { x: x(10 ** power), y: height - bottom + 17, "text-anchor": "middle" });
    text("operacija u faktorizaciji", { x: (left + width - right) / 2, y: height - 6, "text-anchor": "middle" });
    // A name goes next to its dot, on the first side where it covers neither a dot nor another name.
    const boxes = dots.map((d) => ({ x: x(d.work) - 6, y: y(d.gain) - 6, wide: 12, high: 12 }));
    const isFree = (a) => a.x + a.wide < width && a.x > left && a.y + a.high < height - bottom
      && boxes.every((b) => a.x + a.wide <= b.x || b.x + b.wide <= a.x || a.y + a.high <= b.y || b.y + b.high <= a.y);
    for (const d of [...dots].sort((a, b) => b.gain - a.gain)) {
      const [cx, cy, wide, high] = [x(d.work), y(d.gain), 7 * d.name.length, 13], places = [];
      for (let away = 0; away <= 60; away += 4) {
        for (const up of away ? [-away, away] : [0]) places.push([cx + 10, cy - 7 + up], [cx - 10 - wide, cy - 7 + up]);
      }
      const [tx, ty] = places.find(([px, py]) => isFree({ x: px, y: py, wide, high })) || places[0];
      boxes.push({ x: tx, y: ty, wide, high });
      if (Math.abs(ty + 7 - cy) > 10) {
        chart.append(svg("line", { x1: cx, y1: cy, x2: tx > cx ? tx - 2 : tx + wide + 2, y2: ty + 7, stroke: "var(--axis)" }));
      }
      const dot = svg("circle", { cx, cy, r: 5, fill: "var(--accent)", stroke: "var(--surface)", "stroke-width": 2 });
      chart.append(tip.on(dot, d.name, [{ value: format.ratio(d.gain), label: `ubrzanje, ${format.threads(threads)}` },
        { value: format.short(d.work), label: "operacija" }]));
      text(d.name, { x: tx, y: ty + 11, class: "label" });
    }
    return chart;
  }

  // The table in a few words: against whom we win, and how much the threads give.
  function summary(m, threads) {
    const rows = rowsOf(m, threads).filter((r) => r.ratio);
    if (!rows.length) return null;
    const names = (list) => list.map((r) => r.name).join(", ");
    const faster = rows.filter((r) => r.ratio >= 1.03), tie = rows.filter((r) => r.ratio > 0.97 && r.ratio < 1.03);
    const slower = rows.filter((r) => r.ratio <= 0.97);
    const said = [`${threads === 1 ? "Na jednoj niti" : `Sa ${format.threads(threads)}`} naš solver je brži od najbržeg Eigenovog `
      + `na ${faster.length} od ${rows.length} matrica`];
    if (tie.length) said.push(`, izjednačen na ${tie.length === 1 ? "jednoj" : tie.length} (${names(tie)})`);
    if (slower.length) said.push(`, a sporiji na ${slower.length === 1 ? "jednoj" : slower.length} (${names(slower)})`);
    said.push(".");
    const gains = rows.map((r) => r.gains.get(threads)).filter(Boolean);
    if (threads > 1 && gains.length) {
      said.push(` Ubrzanje od jedne do ${format.threads(threads)} je između ${format.ratio(Math.min(...gains))} i ${format.ratio(Math.max(...gains))}.`);
    }
    return h("p", { class: "lead", style: { "margin-bottom": "26px" } }, said.join(""));
  }

  function about(a) {
    const date = `${Number(a.run_id.slice(6, 8))}. ${Number(a.run_id.slice(4, 6))}. ${a.run_id.slice(0, 4)}.`;
    const items = [["Procesor", a.cpu], ["Jezgara", a.physical_cores], ["Memorija", `${String(a.ram_gb).replace(".", ",")} GB`],
      ["Kompajler", a.compiler], ["Eigen", a.eigen_version], ["MKL", a.mkl_version], ["CHOLMOD", a.cholmod_version], ["Kod", a.git_commit],
      ["Mjereno", date]].filter(([, value]) => value);
    return h("dl", { class: "facts", style: { "max-width": "460px" } }, items.map(([name, value]) => h("div", null, h("dt", null, name), h("dd", null, String(value)))));
  }

  P08.tabs.push({
    id: "rezultati", title: "Rezultati",
    render(root, m) {
      if (!m || !m.entries.length) {
        return root.append(h("p", { class: "note" }, m && m.error ? m.error
          : ["Još nema mjerenja. Pravi ih komanda ", h("code", null, "./run.sh bench --quick")]));
      }
      const counts = threadCounts(m), threads = shownThreads(m);
      const place = h("div"), fill = () => place.replaceChildren(overview(m, threads, fill));
      fill();
      const chart = threads > 1 ? workChart(m, threads) : null;
      return root.append(
        summary(m, threads),
        h("section", null, h("h2", null, "Sve matrice"),
          h("p", null, "S(p) je ubrzanje cijelog posla sa p niti, a jača boja znači veću efikasnost. Odnos je vrijeme najbržeg drugog solvera, "
            + "sa najviše toliko niti, podijeljeno vremenom solvera ssolve."),
          counts.length > 1 ? h("div", { class: "filters" }, h("span", { class: "field" }, "Niti",
            Object.assign(choice(counts.map((c) => [c, String(c)]), threads, (value) => {
              P08.state.threads = value;
              P08.render();
            }, "Broj niti"), { className: "threads" }))) : null, place),
        chart ? h("section", null, h("h2", null, "Ubrzanje i količina posla"),
          h("p", null, `Svaka tačka je jedna matrica, sa ${format.threads(threads)}.`), chart) : "",
        h("section", null, h("h2", null, "Kako je mjereno"),
          h("p", null, "Vremena su medijan ponavljanja u dva odvojena prolaza. Svaka nit ima svoju fizičku jezgru."), about(m.about)));
    },
  });
})();
