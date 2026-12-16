"use strict";
// Ranije (CG): the conjugate gradient solver of the earlier phases, and why the comparison moved on from it.

(() => {
  // Our plain method, our best parallel preconditioner, and Eigen's own. The two machines name Eigen's differently.
  const SHOWN = [[["cg_jacobi"], "naš CG, Jacobi", "s1"], [["cg_ic0_rcm_bj"], "naš CG, RCM + IC(0) po blokovima", "s3"],
    [["eigen_e1_omp", "eigen_e1"], "Eigen CG, Jacobi", "s2"]];

  function card(source) {
    const series = SHOWN.map(([names, label, role]) => {
      const found = source.methods.find((x) => names.includes(x.method) && x.points.length > 1);
      return found && found.sequential
        ? { name: label, colour: `var(--${role})`, points: found.points.map(([threads, ms]) => [threads, found.sequential / ms]) } : null;
    }).filter(Boolean);
    const counts = [...new Set(source.methods.flatMap((x) => x.points.map(([threads]) => threads)))].sort((a, b) => a - b);
    return h("div", { class: "card" }, h("h3", null, source.cpu),
      lineChart(series, { label: `Ubrzanje iteracije CG-a na ${source.cpu}` }),
      h("p", { class: "note small", style: { "margin-top": "8px" } }, source.note),
      table([["Metoda"], ["Bez niti", 1], ...counts.map((c) => [format.threads(c), 1])],
        source.methods.map((x) => [x.method, x.sequential ? format.time(x.sequential / 1e3) : "",
          ...counts.map((c) => {
            const point = x.points.find(([threads]) => threads === c);
            return point ? format.time(point[1] / 1e3) : "";
          })]), "Vrijeme jedne iteracije, sve metode"),
      h("p", { class: "note small", style: { "margin-top": "8px" } }, "Izvor: ", h("code", null, source.source)));
  }

  // The time of both conjugate gradients and of our direct solver, one thread each, on the same matrices.
  function comparedWithDirect() {
    const m = P08.data.machines.find((x) => x.iterative.length);
    if (!m) return [];
    const solvers = [["ours-cholesky", "naš Cholesky", "s1"], ["ours-cg", "naš CG, RCM + IC(0)", "s3"], ["eigen-cg", "Eigen CG, Jacobi", "s2"]];
    const all = [...m.entries, ...m.iterative].filter((e) => e.threads === 1 && e.total_s);
    const names = [...new Set(m.iterative.map((e) => e.matrix))];
    const found = (name) => solvers.map(([solver, label, role]) => [all.find((e) => e.matrix === name && e.solver === solver), label, role])
      .filter(([e]) => e);
    const state = (e) => (solved(e) ? "" : `, ${P08.data.statuses[e.status] || e.status}`);
    return [
      h("h2", null, "Zašto direktni solver"),
      h("p", { class: "note" }, "Vrijeme do rješenja na jednoj niti, do reziduala 10⁻¹⁰. CG-u treba sve više iteracija što je matrica lošije uslovljena, a direktni solver "
        + "uvijek uradi isti broj operacija."),
      h("div", { class: "card" },
        legend([...solvers.map(([, label, role]) => [label, `var(--${role})`, "dot"]), ["nije konvergiralo", "var(--surface)", "dot open"]]),
        logDots(names.map((name) => [name, found(name).map(([e, label, role]) => ({ value: e.total_s, colour: `var(--${role})`,
          ours: e.solver === "ours-cholesky", open: !solved(e), text: format.time(e.total_s), label: label + state(e) }))]),
        { tick: (t) => (t < 0 ? `${10 ** (t + 3)} ms` : `${10 ** t} s`) })),
      table([["Matrica"], ["Solver"], ["Vrijeme", 1], ["Iteracije", 1], ["Rezidual", 1], ["Ishod"]], names.flatMap((name) => found(name).map(([e, label]) =>
        [name, label, format.time(e.total_s), e.iterations ? format.number(e.iterations) : "", format.power(e.rel_residual), P08.data.statuses[e.status] || "riješeno"])))];
  }

  P08.tabs.push({
    id: "ranije", title: "Ranije (CG)", filters: [], withoutData: true,
    render(root) {
      root.append(
        h("h2", { style: { "margin-top": 0 } }, "Konjugovani gradijenti"),
        h("p", { class: "note" }, "U ranijim fazama smo pravili i paralelizovali iterativni solver. I dalje je koristan na ogromnim matricama čiji faktor L ne "
          + "staje u memoriju. Profesorove matrice su male i loše uslovljene, pa se sa Eigenom sada poredi direktni Cholesky."),
        ...comparedWithDirect(),
        h("h2", null, "Ubrzanje jedne iteracije na thermal2"),
        h("p", { class: "note" }, "U odnosu na istu metodu bez niti. CG skoro sve vrijeme čita matricu iz memorije, pa ubrzanje stane kad se potroši "
          + "propusnost memorije: na laptopu već sa dvije jezgre."),
        legend(SHOWN.map(([, label, role]) => [label, `var(--${role})`, "line"])),
        h("div", { class: "pair" }, P08.data.cg.map(card)));
    },
  });
})();
