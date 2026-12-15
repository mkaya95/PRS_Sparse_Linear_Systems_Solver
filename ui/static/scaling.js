"use strict";
// Skaliranje: what more threads bring, for us and for the two parallel libraries behind Eigen.

(() => {
  const SERIES = [["ours-cholesky", "s1"], ["eigen-pardiso", "s2"], ["eigen-cholmod", "s3"]];
  let shown = "speedup";

  function charts(m) {
    const speedup = shown === "speedup";
    const cards = [], rows = [];
    for (const { name } of m.matrices) {
      const series = SERIES.map(([solver, role]) => {
        const done = m.entries.filter((e) => e.matrix === name && e.solver === solver && solved(e)).sort((a, b) => a.threads - b.threads);
        const one = done.find((e) => e.threads === 1);
        if (!one || done.length < 2) return null;
        for (const e of done) {
          rows.push([name, P08.data.labels[solver], String(e.threads), format.time(e.total_s), format.ratio(one.total_s / e.total_s),
            format.percent(one.total_s / e.total_s / e.threads)]);
        }
        return { name: P08.data.labels[solver], colour: `var(--${role})`,
          points: done.map((e) => [e.threads, speedup ? one.total_s / e.total_s : e.total_s]) };
      }).filter(Boolean);
      if (!series.length) continue;
      cards.push(h("div", { class: "card" }, h("h3", null, name), lineChart(series, {
        ideal: speedup, yFormat: speedup ? format.ratio : format.time,
        label: `${name}: ${speedup ? "ubrzanje" : "vrijeme"} po broju niti` })));
    }
    if (!cards.length) return [h("p", { class: "note" }, "Na ovoj mašini je mjerena samo jedna nit.")];
    return [h("div", { class: "multiples" }, cards),
      table([["Matrica"], ["Solver"], ["Niti", 1], ["Ukupno", 1], ["Ubrzanje", 1], ["Iskorištenost", 1]], rows)];
  }

  P08.tabs.push({
    id: "skaliranje", title: "Skaliranje", filters: ["machine"],
    render(root, m) {
      const place = h("div"), pick = h("div", { class: "filters", style: { margin: "14px 0" } });
      const fill = () => {
        pick.replaceChildren(choice([["speedup", "Ubrzanje"], ["time", "Vrijeme"]], shown, (value) => {
          shown = value;
          fill();
        }, "Šta se prikazuje"),
        legend([...SERIES.map(([solver, role]) => [P08.data.labels[solver], `var(--${role})`, "line"]),
          ...(shown === "speedup" ? [["idealno ubrzanje", null, "dash"]] : [])]));
        place.replaceChildren(...charts(m));
      };
      root.append(
        h("h2", { style: { "margin-top": 0 } }, "Šta donosi više niti"),
        h("p", { class: "note" }, "Ubrzanje je vrijeme istog solvera na jednoj niti podijeljeno sa vremenom na više niti, za cijelo rješavanje. "
          + "Solver koji je spor na jednoj niti lakše pokaže veliko ubrzanje, pa uz njega treba gledati i vrijeme. "
          + "Eigenovi SimplicialLLT i SimplicialLDLT nemaju paralelnu verziju."),
        pick, place);
      fill();
    },
  });
})();
