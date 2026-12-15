"use strict";
// Tačnost: how exact the answers are, ours against every Eigen solver.

(() => {
  // One row per matrix, one dot per solver, on a scale of powers of ten.
  function dots(m, threads, key, limit) {
    const rows = m.matrices.map(({ name }) => [name, m.entries.filter((e) => e.matrix === name && solved(e) && e[key] > 0
      && !e.solver.endsWith("-cg") && (e.threads === threads || (threads > 1 && e.threads === 1
        && !entry(m, name, e.solver, threads))))]).filter(([, list]) => list.length);
    const logs = rows.flatMap(([, list]) => list.map((e) => Math.log10(e[key]))).concat(limit ? [Math.log10(limit)] : []);
    const lo = Math.floor(Math.min(...logs)), hi = Math.ceil(Math.max(...logs) + 0.01);
    const at = (value) => (100 * (Math.log10(value) - lo)) / (hi - lo);
    const every = hi - lo > 9 ? 2 : 1;
    const ticks = Array.from({ length: hi - lo + 1 }, (_, i) => lo + i).filter((t) => (t - lo) % every === 0);
    const lines = () => [...ticks.map((t) => h("span", { class: "line", style: { left: `${at(10 ** t)}%` } })),
      limit ? h("span", { class: "limit", style: { left: `${at(limit)}%` } }) : null];
    return h("div", null, rows.map(([name, list]) => h("div", { class: "dot-row" }, h("span", null, name),
      h("div", { class: "dot-track" }, lines(), [...list].sort((a) => (a.solver === "ours-cholesky" ? 1 : -1)).map((e) => {
        const ours = e.solver === "ours-cholesky";
        return tip.on(h("span", { class: `dot${ours ? " ours" : ""}`, style: {
          left: `${at(e[key])}%`, "--dot": `var(--${ours ? "s1" : "other-1"})` } }), name,
        [{ value: format.power(e[key]), label: `${P08.data.labels[e.solver]}, ${format.threads(e.threads)}` }]);
      })))),
    h("div", { class: "dot-row", style: { height: "20px" } }, h("span"), h("div", { class: "dot-track" },
      ticks.map((t) => h("span", { class: "tick", style: { left: `${at(10 ** t)}%` } }, format.ten(t))))));
  }

  P08.tabs.push({
    id: "tacnost", title: "Tačnost", filters: ["machine", "threads"],
    render(root, m) {
      const threads = shownThreads(m);
      const key = () => legend([["naš Cholesky", "var(--s1)", "dot"], ["Eigenovi solveri", "var(--other-1)", "dot"]]);
      root.append(
        h("h2", { style: { "margin-top": 0 } }, "Rezidual"),
        h("p", { class: "note" }, "‖b − A·x‖ / ‖b‖: koliko dobro izračunato x zadovoljava sistem. Računa ga kod odvojen od svih solvera. "
          + `Rezultat se prihvata ako je ispod ${format.ten(-10)}.`),
        h("div", { class: "card" }, legend([["naš Cholesky", "var(--s1)", "dot"], ["Eigenovi solveri", "var(--other-1)", "dot"],
          [`granica ${format.ten(-10)}`, null, "dash"]]), dots(m, threads, "rel_residual", 1e-10)),
        h("h2", null, "Greška rješenja"),
        h("p", { class: "note" }, "‖x − x₀‖ / ‖x₀‖: koliko je x udaljeno od tačnog rješenja x₀, koje znamo jer smo iz njega napravili b. "
          + "Zavisi od uslovljenosti matrice, pa je na istoj matrici slična za sve solvere."),
        h("div", { class: "card" }, key(), dots(m, threads, "fwd_error")),
        table([["Matrica"], ["Solver"], ["Niti", 1], ["Rezidual", 1], ["Greška rješenja", 1]],
          m.entries.filter(solved).map((e) => [e.matrix, P08.data.labels[e.solver], String(e.threads), format.power(e.rel_residual),
            format.power(e.fwd_error)])));
    },
  });
})();
