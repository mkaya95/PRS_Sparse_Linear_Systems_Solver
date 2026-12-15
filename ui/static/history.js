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

  P08.tabs.push({
    id: "ranije", title: "Ranije (CG)", filters: [], withoutData: true,
    render(root) {
      root.append(
        h("h2", { style: { "margin-top": 0 } }, "Konjugovani gradijenti"),
        h("p", { class: "note" }, "U ranijim fazama smo pravili i paralelizovali iterativni solver. Na velikim, dobro uslovljenim matricama iz prakse je i dalje "
          + "koristan, jer troši malo memorije. Dvije od tri profesorove matrice su kompleksne, a naš CG radi samo sa realnim. Direktni solver sve tri riješi za "
          + "nekoliko desetina milisekundi. Zato se sa Eigenom sada poredi Cholesky."),
        h("h2", null, "Ubrzanje jedne iteracije na thermal2"),
        h("p", { class: "note" }, "U odnosu na istu metodu bez niti. CG skoro sve vrijeme čita matricu iz memorije, pa ubrzanje stane kad se potroši "
          + "propusnost memorije: na laptopu već sa dvije jezgre."),
        legend(SHOWN.map(([, label, role]) => [label, `var(--${role})`, "line"])),
        h("div", { class: "pair" }, P08.data.cg.map(card)));
    },
  });
})();
