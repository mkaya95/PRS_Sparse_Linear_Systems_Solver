"use strict";
// The end of CG: conjugate gradients against our direct solver, and the speed-up of the earlier phases.

(() => {
  // Our plain method, our best parallel preconditioner, and Eigen's own. The two machines name Eigen's differently.
  const SHOWN = [[["cg_jacobi"], "ssolve CG, Jacobi", "s1"], [["cg_ic0_rcm_bj"], "ssolve CG, IC(0)", "s3"],
    [["eigen_e1_omp", "eigen_e1"], "Eigen CG, Jacobi", "s2"]];

  function card(source) {
    const series = SHOWN.map(([names, label, role]) => {
      const found = source.methods.find((x) => names.includes(x.method) && x.points.length > 1);
      return found && found.sequential
        ? { name: label, colour: `var(--${role})`, points: found.points.map(([threads, ms]) => [threads, found.sequential / ms]) } : null;
    }).filter(Boolean);
    const counts = [...new Set(source.methods.flatMap((x) => x.points.map(([threads]) => threads)))].sort((a, b) => a - b);
    return h("div", null, h("h3", null, source.cpu),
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
  function comparedWithDirect(here) {
    const m = here && here.iterative.length ? here : P08.data.machines.find((x) => x.iterative.length);
    if (!m) return "";
    // On one thread both of our IC(0) variants are IC(0) of the whole matrix; older measurements have only the block one.
    const solvers = [[["ours-cholesky"], "ssolve", "s1"], [["ours-cg-ic0", "ours-cg-bj"], "ssolve CG, RCM + IC(0)", "s3"],
      [["eigen-cg"], "Eigen CG, Jacobi", "s2"]];
    const all = [...m.entries, ...m.iterative].filter((e) => e.threads === 1 && e.total_s);
    const names = [...new Set(m.iterative.map((e) => e.matrix))];
    const pick = (name, solver) => solver.map((s) => all.find((e) => e.matrix === name && e.solver === s)).find((e) => e);
    const found = (name) => solvers.map(([solver, label, role]) => [pick(name, solver), label, role])
      .filter(([e]) => e);
    const state = (e) => (solved(e) ? "" : `, ${P08.data.statuses[e.status] || e.status}`);
    return h("section", null,
      h("h2", null, "CG i direktni solver"),
      h("p", null, "Vrijeme do rješenja na jednoj niti, do reziduala 10⁻¹⁰. CG-u treba sve više iteracija što je matrica lošije uslovljena, a direktni solver "
        + "uvijek uradi isti broj operacija, pa je na matricama iz zadatka (pegase) desetine do stotine puta brži. CG pobjeđuje gdje faktor naraste mnogo više od "
        + "matrice: na generisanim grafovima i na velikim 3D problemima."),
      h("div", null,
        legend([...solvers.map(([, label, role]) => [label, `var(--${role})`, "dot"]), ["nije konvergiralo", "var(--surface)", "dot open"]]),
        logDots(names.map((name) => [name, found(name).map(([e, label, role]) => ({ value: e.total_s, colour: `var(--${role})`,
          ours: e.solver === "ours-cholesky", open: !solved(e), text: format.time(e.total_s), label: label + state(e) }))]),
        { tick: (t) => (t < 0 ? `${10 ** (t + 3)} ms` : `${10 ** t} s`) })),
      table([["Matrica"], ["Solver"], ["Vrijeme", 1], ["Iteracije", 1], ["Rezidual", 1], ["Ishod"]], names.flatMap((name) => found(name).map(([e, label]) =>
        [name, label, format.time(e.total_s), e.iterations ? format.number(e.iterations) : "", format.power(e.rel_residual), P08.data.statuses[e.status] || "riješeno"]))));
  }

  P08.iterative = (root, m) => root.append(comparedWithDirect(m),
    h("section", null, h("h2", null, "Ranije faze: ubrzanje iteracije na thermal2"),
      h("p", null, "Ubrzanje jedne iteracije na thermal2, u odnosu na istu metodu bez niti. CG skoro sve vrijeme čita matricu iz memorije, pa ubrzanje "
        + "stane kad se potroši propusnost memorije."),
      h("div", { class: "pair" }, P08.data.cg.map(card))));
})();
