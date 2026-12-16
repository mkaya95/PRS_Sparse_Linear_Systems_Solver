"use strict";
// Pregled: is our solver faster than Eigen, on which matrices, and where does the time go.

(() => {
  let showAll = false;
  const upTo = (threads) => (threads === 1 ? "na jednoj niti" : `sa najviše ${format.threads(threads)}`);

  // The four variants the assignment asks for: each side with one thread and with several. Where none of Eigen's
  // solvers finished, each of them says why, so that it does not look as if only ours had failed.
  function variants(m, matrix, threads) {
    const best = (limit) => m.entries.filter((e) => e.matrix === matrix && P08.data.eigen.includes(e.solver)
      && e.threads <= limit && solved(e)).sort((a, b) => a.total_s - b.total_s)[0];
    const counts = threads === 1 ? [1] : [1, threads];
    const rows = [];
    for (const count of counts) {
      const e = best(count);
      if (!e) {
        if (count === 1) rows.push(...everySolver(m, matrix, 1).filter(([other]) => P08.data.eigen.includes(other.solver)));
        continue;
      }
      const name = P08.data.labels[e.solver].replace(/^Eigen /, "");
      rows.push([e, `Eigen, ${format.threads(count)}`, e.threads < count ? `${name}, brži sa ${format.threads(e.threads)}` : name]);
    }
    for (const count of counts) {
      const e = entry(m, matrix, "ours-cholesky", count);
      const said = rows.some(([other]) => other.solver === "ours-cholesky" && !solved(other) && other.reason === e?.reason);
      if (e && !said) rows.push([e, `naš, ${format.threads(count)}`, null]);
    }
    return rows;
  }

  function everySolver(m, matrix, threads) {
    return m.entries.filter((e) => e.matrix === matrix && (e.threads === 1 || e.threads === threads))
      .map((e) => [e, P08.data.labels[e.solver], format.threads(e.threads)]);
  }

  P08.matrixCard = (m, matrix, threads, all) => {
    const rows = (all ? everySolver : variants)(m, matrix.name, threads);
    const longest = Math.max(...rows.filter(([e]) => solved(e)).map(([e]) => e.total_s));
    const facts = P08.data.facts[matrix.name] || {};
    return h("section", { class: "card" },
      h("div", { class: "matrix-head" },
        h("button", { type: "button", title: "Šta solver radi sa ovom matricom", onclick: () => P08.open("matrice", matrix.name) },
          matrix.name),
        facts.professor ? h("span", { class: "tag" }, "profesorova") : null,
        matrix.n ? h("span", { class: "note small" },
          `${format.number(matrix.n)} redova, ${format.short(matrix.nnz)} nenula, ${matrix.complex ? "kompleksna" : "realna"}`)
          : null),
      rows.length ? rows.map(([e, name, detail]) => timeBar(e, longest, name, detail))
        : h("p", { class: "note" }, "Nema mjerenja."));
  };

  // How many times faster than the fastest Eigen. The scale is logarithmic, so twice as fast and twice as slow
  // are equally far from the line.
  function ratioChart(m, threads) {
    const rows = m.matrices.map(({ name }) => entry(m, name, "ours-cholesky", threads))
      .filter((e) => e && e.versus).sort((a, b) => b.versus.ratio - a.versus.ratio);
    if (!rows.length) return null;
    const logs = rows.map((e) => Math.log2(e.versus.ratio));
    const lo = Math.min(-0.25, Math.min(...logs) - 0.45), hi = Math.max(0.5, Math.max(...logs) + 0.35);
    const at = (value) => (100 * (Math.log2(value) - lo)) / (hi - lo);
    const ticks = [0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 16].filter((t) => Math.log2(t) >= lo && Math.log2(t) <= hi);
    return h("div", { class: "card" },
      legend([["brži od Eigena", "var(--faster)"], ["sporiji od Eigena", "var(--slower)"]]),
      rows.map((e) => {
        const { ratio, solver, threads: theirs } = e.versus, faster = ratio >= 1;
        const other = entry(m, e.matrix, solver, theirs), name = P08.data.labels[solver];
        const row = h("div", { class: "ratio-row" }, h("span", null, e.matrix),
          h("div", { class: "ratio-track" },
            ticks.map((t) => h("span", { class: `line${t === 1 ? " one" : ""}`, style: { left: `${at(t)}%` } })),
            h("i", { style: {
              left: `${Math.min(at(1), at(ratio))}%`, width: `${Math.abs(at(ratio) - at(1))}%`,
              background: `var(--${faster ? "faster" : "slower"})`, "border-radius": faster ? "0 4px 4px 0" : "4px 0 0 4px" } }),
            h("b", { style: faster ? { left: `calc(${at(ratio)}% + 7px)` } : { right: `calc(${100 - at(ratio)}% + 7px)` } },
              format.ratio(ratio))),
          h("span", { class: "against" }, `${name}, ${format.threads(theirs)}`));
        return tip.on(row, e.matrix, [
          { value: format.time(e.total_s), label: `naš, ${format.threads(e.threads)}`, colour: "var(--ours-2)" },
          { value: format.time(other.total_s), label: `${name}, ${format.threads(theirs)}`, colour: "var(--other-2)" },
        ]);
      }),
      h("div", { class: "ratio-row", style: { height: "20px" } }, h("span"),
        h("div", { class: "ratio-track" }, ticks.map((t) =>
          h("span", { class: "tick", style: { left: `${at(t)}%` } }, t === 1 ? "isto" : `${String(t).replace(".", ",")}×`))),
        h("span")));
  }

  function tiles(m, threads) {
    const compared = (count) => m.matrices.map(({ name }) => entry(m, name, "ours-cholesky", count)).filter((e) => e && e.versus);
    const now = compared(threads), single = compared(1);
    if (!now.length) return null;
    const mean = (list) => Math.exp(list.reduce((sum, e) => sum + Math.log(e.versus.ratio), 0) / list.length);
    const gains = now.filter((e) => solved(entry(m, e.matrix, "ours-cholesky", 1)))
      .map((e) => [e.matrix, entry(m, e.matrix, "ours-cholesky", 1).total_s / e.total_s]).sort((a, b) => b[1] - a[1]);
    const worst = now.reduce((a, b) => (b.rel_residual > a.rel_residual ? b : a));
    return h("div", { class: "tiles" },
      tile("Brži od najbržeg Eigena", `${now.filter((e) => e.versus.ratio >= 1).length} od ${now.length}`,
        `matrica, ${upTo(threads)}`),
      tile("Prosječan odnos", format.ratio(mean(now)),
        `geometrijska sredina${threads > 1 && single.length ? `. Na jednoj niti ${format.ratio(mean(single))}` : ""}`),
      threads > 1 && gains.length
        ? tile(`Najveća dobit od ${format.threads(threads)}`, format.ratio(gains[0][1]), `naš solver na ${gains[0][0]}`) : null,
      tile("Najveći rezidual", format.power(worst.rel_residual), `${worst.matrix}. Prihvata se do ${format.ten(-10)}`));
  }

  function about(a) {
    const date = `${Number(a.run_id.slice(6, 8))}. ${Number(a.run_id.slice(4, 6))}. ${a.run_id.slice(0, 4)}.`;
    return h("p", { class: "note small", style: { "margin-top": "18px" } },
      `Mjereno ${date} na procesoru ${a.cpu} (${a.physical_cores} jezgara, ${String(a.ram_gb).replace(".", ",")} GB memorije). `
      + `${a.compiler}, Eigen ${a.eigen_version}${a.mkl_version ? `, MKL ${a.mkl_version}` : ""}`
      + `${a.cholmod_version ? `, CHOLMOD ${a.cholmod_version}` : ""}. Vremena su medijan ponavljanja. `
      + "Svi solveri dobijaju istu matricu, istu desnu stranu i iste opcije kompajlera.");
  }

  P08.tabs.push({
    id: "pregled", title: "Pregled", filters: ["machine", "threads"],
    render(root, m) {
      const threads = shownThreads(m);
      const cards = h("div", { class: "matrices" }), pick = h("div", { class: "filters", style: { margin: "0 0 14px" } });
      const fill = () => {
        pick.replaceChildren(choice([[false, "Četiri varijante"], [true, "Svi solveri"]], showAll, (value) => {
          showAll = value;
          fill();
        }, "Koji solveri"));
        cards.replaceChildren(...m.matrices.map((matrix) => P08.matrixCard(m, matrix, threads, showAll)));
      };
      fill();
      root.append(
        tiles(m, threads) || "",
        h("h2", null, "Odnos prema najbržem Eigenu"),
        h("p", { class: "note" }, "Na svakoj matrici poredimo se sa onim Eigenovim direktnim solverom koji je na njoj najbrži, "
          + `${upTo(threads)}.`),
        ratioChart(m, threads) || h("p", { class: "note" }, "Nema matrice na kojoj su izmjerena oba solvera."),
        h("h2", null, "Vremena po matricama"), phaseLegend(), pick, cards,
        table([["Matrica"], ["Solver"], ["Niti", 1], ["Analiza", 1], ["Faktorizacija", 1], ["Rješavanje", 1], ["Ukupno", 1],
          ["Odnos", 1], ["Rezidual", 1]],
        m.entries.map((e) => [e.matrix, P08.data.labels[e.solver], String(e.threads), ...(solved(e)
          ? [...["analyze_s", "factor_s", "solve_s", "total_s"].map((key) => format.time(e[key])),
            e.versus ? format.ratio(e.versus.ratio) : "", format.power(e.rel_residual)]
          : [P08.data.statuses[e.status] || e.status, "", "", "", "", ""])]),
        "Tabela svih mjerenja"),
        about(m.about));
    },
  });
})();
