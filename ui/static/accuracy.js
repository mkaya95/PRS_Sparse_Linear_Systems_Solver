"use strict";
// Tačnost: how exact the answers are, ours against every Eigen solver.

(() => {
  // One row per matrix, one dot per solver.
  function dots(m, threads, key, limit) {
    const shown = (name, e) => e.matrix === name && solved(e) && e[key] > 0 && !e.solver.endsWith("-cg")
      && (e.threads === threads || (threads > 1 && e.threads === 1 && !entry(m, name, e.solver, threads)));
    return logDots(m.matrices.map(({ name }) => [name, m.entries.filter((e) => shown(name, e)).map((e) => {
      const ours = e.solver === "ours-cholesky";
      return { value: e[key], colour: `var(--${ours ? "s1" : "other-1"})`, ours, text: format.power(e[key]),
        label: `${P08.data.labels[e.solver]}, ${format.threads(e.threads)}` };
    })]), { limit });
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
