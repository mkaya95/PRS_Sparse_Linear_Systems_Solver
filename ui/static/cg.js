"use strict";
// CG: Eigen's conjugate gradients and ours on one machine, with every thread count, and the memory that bounds them.

(() => {
  const EIGEN = ["eigen-cg", "eigen-cg-ic"], OURS = ["ours-cg", "ours-cg-ic0", "ours-cg-bj"];
  const NAMES = { "eigen-cg": "Eigen CG, Jacobi", "eigen-cg-ic": "Eigen CG, IC", "ours-cg": "ssolve CG, Jacobi",
    "ours-cg-ic0": "ssolve CG, RCM + IC(0)", "ours-cg-bj": "ssolve CG, blok IC(0)" };
  const COLOURS = { "eigen-cg": "var(--s2)", "eigen-cg-ic": "var(--other-2)", "ours-cg": "var(--s1)", "ours-cg-ic0": "var(--s3)",
    "ours-cg-bj": "var(--ours-3)" };
  const CACHE = 16e6; // the last level cache of the laptops we measured on; a matrix above it is read from memory
  const state = { matrix: null };

  const done = (e) => e && e.status === "ok" && e.total_s > 0;
  const runs = (m, matrix, solver) => m.iterative.filter((e) => e.matrix === matrix && e.solver === solver && done(e));
  const at = (m, matrix, solver, threads) => runs(m, matrix, solver).find((e) => e.threads === threads);
  const fastest = (list) => list.reduce((a, e) => (!a || e.total_s < a.total_s ? e : a), null);
  // The fastest of these solvers: on one thread (multi false), on more (true) or on any number (null).
  const best = (m, matrix, solvers, multi = null) =>
    fastest(solvers.flatMap((s) => runs(m, matrix, s)).filter((e) => multi === null || (e.threads > 1) === multi));
  const counts = (m) => [...new Set(m.iterative.map((e) => e.threads))].sort((a, b) => a - b);
  const names = (m) => [...new Set(m.iterative.map((e) => e.matrix))];
  const size = (m, matrix) => m.iterative_matrices.find((x) => x.name === matrix) || {};
  const span = (values) => (values.length ? `${format.ratio(Math.min(...values))} do ${format.ratio(Math.max(...values))}` : "");

  // Bytes one Jacobi iteration moves: every array a step reads or writes, once, and one read of an array written without
  // being read. Eigen makes a pass for each vector operation; ours joins them and leaves out the unit diagonal of D^-1/2 A D^-1/2.
  function bytes(m, matrix, ours) {
    const { n = 0, nnz = 0, complex = false } = size(m, matrix);
    if (ours) {
      const k = complex ? 2 : 1, rows = n * k, nonzeros = nnz * k * k;
      return (nonzeros - rows) * 12 + 8 * (rows + 1) + 13 * 8 * rows;
    }
    const w = complex ? 16 : 8;
    return nnz * (w + 4) + 4 * (n + 1) + 21 * w * n;
  }
  const rate = (m, e) => (bytes(m, e.matrix, e.solver.startsWith("ours")) * e.iterations) / e.solve_s / 1e9;
  const large = (m) => names(m).filter((name) => at(m, name, "eigen-cg", 1) && at(m, name, "ours-cg", 1)
    && bytes(m, name, false) >= CACHE);

  function summary(m) {
    const big = large(m);
    if (!big.length) return "";
    const multi = big.map((name) => [name, best(m, name, ["eigen-cg"]), best(m, name, ["ours-cg"], true)]).filter(([, e, o]) => e && o)
      .map(([name, e, o]) => [name, e.total_s / o.total_s]);
    const win = multi.filter(([, r]) => r >= 1.03), lose = multi.filter(([, r]) => r <= 0.97);
    const top = big.map((name) => [best(m, name, EIGEN), best(m, name, OURS)]).filter(([e, o]) => e && o).map(([e, o]) => e.total_s / o.total_s);
    const gain = (solver) => big.map((name) => [at(m, name, solver, 1), best(m, name, [solver], true)]).filter(([a, b]) => a && b)
      .map(([a, b]) => a.total_s / b.total_s);
    return h("p", { class: "lead", style: { "margin-bottom": "26px" } },
      `Na ${big.length} velikih matrica, čiji podaci ne staju u keš, naš CG sa Jacobi prekondicionerom je sa nitima brži od Eigenovog sa istim `
      + `prekondicionerom na ${win.length}, ${span(win.map(([, r]) => r))}`
      + (lose.length ? `, a sporiji na ${lose.map(([name]) => name).join(", ")}` : "")
      + `. Sa IC(0) je naš najbrži CG ${span(top)} brži od najbržeg Eigenovog. Eigen nitima dijeli samo množenje matrice vektorom i ubrza se `
      + `${span(gain("eigen-cg"))}, a naš CG, kojem je paralelna cijela iteracija, ${span(gain("ours-cg"))}.`);
  }

  // Time and bandwidth of the two Jacobi CGs on one matrix, against the number of threads.
  function jacobi(m, refresh) {
    const list = names(m), matrix = list.includes(state.matrix) ? state.matrix : list.includes("thermal2") ? "thermal2" : list[0];
    const solvers = ["eigen-cg", "ours-cg"];
    const series = (value) => solvers.map((solver) => ({ name: NAMES[solver], colour: COLOURS[solver],
      points: runs(m, matrix, solver).sort((a, b) => a.threads - b.threads).map((e) => [e.threads, value(e)]) }))
      .filter((s) => s.points.length);
    const time = series((e) => e.total_s), speed = series((e) => rate(m, e));
    const stream = m.bandwidth.read || {};
    const limit = Object.entries(stream).map(([threads, value]) => [Number(threads), value]).sort((a, b) => a[0] - b[0]);
    if (limit.length) speed.push({ name: "memorija (STREAM)", colour: "var(--other-2)", points: limit });
    const threads = counts(m);
    const cell = (e) => (e ? format.time(e.total_s) + (e.unstable ? "*" : "") : "");
    const fail = (name, solver) => (m.iterative.some((e) => e.matrix === name && e.solver === solver && e.status === "not_converged")
      ? "nije konv." : "");
    return h("section", null, h("h2", null, "Isti prekondicioner: Jacobi"),
      h("p", null, "Oba CG-a koriste Jacobi prekondicioner i trebaju isti broj iteracija, pa se razlikuju samo po cijeni iteracije i po tome šta "
        + "dijele nitima. Propusnost je procjena bajtova po iteraciji iz koda, puta broj iteracija, podijeljeno vremenom."),
      h("div", { class: "filters" }, h("span", { class: "field" }, "Matrica", choice(list.map((name) => [name, name]), matrix, (value) => {
        state.matrix = value;
        refresh();
      }, "Matrica"))),
      threads.length < 2 ? h("p", { class: "note" }, "Ovdje je CG mjeren samo sa jednom niti.") : time.length ? h("div", { class: "pair" },
        h("div", null, h("h3", null, "Vrijeme rješavanja"), lineChart(time, { yFormat: format.time, label: `Vrijeme CG-a na ${matrix}` })),
        h("div", null, h("h3", null, "Propusnost memorije"), lineChart(speed, { yFormat: (v) => `${format.number(v)} GB/s`,
          label: `Propusnost CG-a na ${matrix}` })))
        : h("p", { class: "note" }, `Na ${matrix} nijedan CG sa Jacobijem nije stigao do rješenja.`),
      table([["Matrica"], ["Iteracija", 1], ...threads.map((c) => [`Eigen, ${format.threads(c)}`, 1]),
        ...threads.map((c) => [`ssolve, ${format.threads(c)}`, 1]), ["Odnos", 1]],
      list.map((name) => {
        const e = best(m, name, ["eigen-cg"]), o = best(m, name, ["ours-cg"], threads.length > 1 ? true : null);
        const any = at(m, name, "ours-cg", 1) || at(m, name, "eigen-cg", 1);
        return [name, any && any.iterations ? format.number(any.iterations) : "",
          ...threads.map((c) => cell(at(m, name, "eigen-cg", c)) || fail(name, "eigen-cg")),
          ...threads.map((c) => cell(at(m, name, "ours-cg", c)) || fail(name, "ours-cg")),
          e && o ? format.ratio(e.total_s / o.total_s) : ""];
      }), "Sva vremena: odnos je najbrži Eigen sa bilo kojim brojem niti prema našem sa više niti; zvjezdica je nestabilno mjerenje"));
  }

  function preconditioners(m) {
    const list = names(m), all = [...EIGEN, ...OURS];
    const text = (e) => `${format.time(e.total_s)}, ${format.threads(e.threads)}, ${format.number(e.iterations)} iteracija`;
    return h("section", null, h("h2", null, "Najbolji prekondicioneri"),
      h("p", null, "Najbrže rješavanje svakog CG-a, sa najboljim brojem niti. Naš IC(0) poslije RCM prenumerisanja smanji broj iteracija više "
        + "od Eigenovog nepotpunog Choleskyja, a njegov faktor je u jednostrukoj preciznosti. Cijeli IC(0) zadrži iteracije, ali mu trouglasta "
        + "rješavanja idu na jednoj niti; blok IC(0) je potpuno paralelan, ali treba više iteracija."),
      legend(all.map((solver) => [NAMES[solver], COLOURS[solver], "dot"])),
      logDots(list.map((name) => [name, all.map((solver) => [solver, best(m, name, [solver])]).filter(([, e]) => e)
        .map(([solver, e]) => ({ value: e.total_s, colour: COLOURS[solver], ours: solver.startsWith("ours"), text: text(e),
          label: NAMES[solver] }))]), { tick: (t) => (t < 0 ? `${10 ** (t + 3)} ms` : `${10 ** t} s`) }),
      table([["Matrica"], ...all.map((solver) => [NAMES[solver], 1]), ["Odnos", 1]], list.map((name) => {
        const e = best(m, name, EIGEN), o = best(m, name, OURS);
        return [name, ...all.map((solver) => {
          const found = best(m, name, [solver]);
          return found ? `${format.time(found.total_s)} (${found.threads}), ${format.number(found.iterations)} it.` : "nije konv.";
        }), e && o ? format.ratio(e.total_s / o.total_s) : ""];
      }), "Sva vremena: u zagradi je broj niti, a odnos je najbrži Eigenov CG prema našem najbržem"));
  }

  function memory(m) {
    const kinds = [["read", "čitanje"], ["copy", "kopiranje"], ["triad", "triad"]].filter(([kind]) => m.bandwidth[kind]);
    if (!kinds.length) return "";
    const threads = [...new Set(kinds.flatMap(([kind]) => Object.keys(m.bandwidth[kind]).map(Number)))].sort((a, b) => a - b);
    const read = m.bandwidth.read || {}, one = read[threads[0]], most = Object.keys(read).length ? Math.max(...Object.values(read)) : null;
    const big = large(m), top = Math.max(...threads);
    const ours = big.map((name) => at(m, name, "ours-cg", top)).filter(Boolean).map((e) => rate(m, e));
    const eigen = big.map((name) => fastest(runs(m, name, "eigen-cg"))).filter(Boolean).map((e) => rate(m, e));
    return h("section", null, h("h2", null, "CG i memorija"),
      h("p", null, "Iteracija CG-a za svaku nenulu pročita najmanje 12 bajtova (vrijednost i kolonu) i uradi dvije operacije, a vektorska "
        + "ažuriranja još manje: oko 0,15 operacija po bajtu. Procesor po bajtu memorije može uraditi desetine operacija, pa CG skoro sve vrijeme "
        + "čeka memoriju. VTune je to potvrdio na i5-1335U: kad smo uklonili pogrešna predviđanja grananja, program je čitao memoriju punom "
        + "brzinom koju jedna jezgra može, a Eigen po iteraciji 2,3 puta više promaši keš, jer svaku vektorsku operaciju radi u svom prolazu."),
      figures([
        one ? ["Jedna nit čita", `${format.number(one, 1)} GB/s`, "STREAM"] : null,
        most ? ["Najviše, sa više niti", `${format.number(most, 1)} GB/s`, one ? `${format.ratio(most / one)} više od jedne niti` : ""] : null,
        ours.length ? [`Naš CG, ${format.threads(top)}`, `${format.number(Math.min(...ours))}–${format.number(Math.max(...ours))} GB/s`,
          "velike matrice"] : null,
        eigen.length ? ["Eigenov CG, najbolji", `${format.number(Math.min(...eigen))}–${format.number(Math.max(...eigen))} GB/s`,
          "množenje paralelno, vektori ne"] : null,
      ]),
      h("p", { style: { "margin-top": "16px" } }, "Naš CG sa nitima dođe do zida memorije, a Eigenov stane prije, jer mu skalarni proizvodi i ažuriranja vektora idu na jednoj "
        + "niti (Amdahlov zakon). Kad je zid dostignut, brži je samo kod koji prenese manje bajtova: zato smo spojili vektorske operacije, "
        + "izbacili jediničnu dijagonalu, faktor IC(0) čuvamo u jednostrukoj preciznosti, a sa nitima kolone kao 16-bitne pomake i rezultat "
        + "upisujemo mimo keša."),
      table([["Test"], ...threads.map((c) => [format.threads(c), 1])], kinds.map(([kind, name]) =>
        [name, ...threads.map((c) => (m.bandwidth[kind][c] ? `${format.number(m.bandwidth[kind][c], 1)} GB/s` : ""))]),
      "Propusnost memorije po broju niti (STREAM, najbolje od ponavljanja)"));
  }

  function why() {
    return h("section", null, h("h2", null, "Zašto smo brži, a gdje nismo"),
      h("ul", null,
        h("li", null, h("b", null, "Manje bajtova po iteraciji. "), "Skalarni proizvod p·Ap se računa u istom prolazu kao množenje, a sva "
          + "ažuriranja i oba zbira u jednom prolazu. Jacobi rješava skalirani sistem čija se jedinična dijagonala ne čuva."),
        h("li", null, h("b", null, "Paralelna cijela iteracija. "), "Redovi se dijele na komade jednakog posla koje niti uzimaju dinamički, a "
          + "zbirovi se sabiraju uvijek istim redom, pa je rezultat isti do bita za svaki broj niti."),
        h("li", null, h("b", null, "Bez pogrešnih predviđanja. "), "Red matrice se čita maskiranim AVX2 instrukcijama umjesto petlje čija "
          + "dužina zavisi od reda; VTune je pokazao da je to bilo 22–34 % vremena."),
        h("li", null, h("b", null, "Gdje smo sporiji. "), "Na jednoj niti na AMD Ryzenu, jer je AVX2 gather iz maskiranog kernela na jezgri Zen 3 "
          + "mikrokod od 23 mikrooperacije, a na Intelovoj 7; na i5-1335U je naš CG na jednoj niti bio brži na svim velikim matricama. "
          + "Na malim matricama, koje staju u keš, Eigen je brži jer naš CG po iteraciji više puta sinhronizuje niti, a kompleksne "
          + "matrice rješava u realnom obliku dvostruke veličine.")),
      h("p", { class: "note small" }, "Sve sa dokazima: završni izvještaj, poglavlja 4 do 8 (docs/Zavrsni_izvjestaj_P08.pdf)."));
  }

  // CG and the direct solver on ever larger 3D meshes, if ./run.sh rast was run on this machine.
  function growth(m) {
    if (!m.growth.length) {
      return h("section", null, h("h2", null, "CG i direktni solver na sve većim 3D mrežama"),
        h("p", null, "Na 3D mrežama posao direktnog solvera raste kao n², a CG-a kao n⁴ᐟ³, pa CG za dovoljno velike sisteme mora pobijediti. ",
          "Na ovoj mašini to još nije izmjereno; komanda ", h("code", null, "./run.sh rast"), " to mjeri za oko pola sata."));
    }
    const sizes = m.growth_matrices.filter((x) => x.n).sort((a, b) => a.n - b.n);
    const solvers = [["ours-cholesky", "ssolve, direktni", "s1"], ["ours-cg", NAMES["ours-cg"], "s2"], ["ours-cg-ic0", NAMES["ours-cg-ic0"], "s3"],
      ["ours-cg-bj", NAMES["ours-cg-bj"], "ours-3"], ["eigen-cg", NAMES["eigen-cg"], "other-2"]];
    const find = (name, solver) => fastest(m.growth.filter((e) => e.matrix === name && e.solver === solver && done(e)));
    const why = (name, solver) => {
      const e = m.growth.find((x) => x.matrix === name && x.solver === solver && !done(x));
      return e ? (P08.data.statuses[e.status] || e.status) + (e.reason ? `: ${e.reason}` : "") : "";
    };
    const label = (x) => (/:\d+$/.test(x.name) ? `${x.name.split(":").pop()}³` : matrixName(x.name));
    return h("section", null, h("h2", null, "CG i direktni solver na sve većim 3D mrežama"),
      h("p", null, "Poissonova jednačina na kocki sa N³ tačaka, sa svim jezgrama. Direktnom solveru posao raste kao n², a memorija kao n⁴ᐟ³; "
        + "CG-u posao raste kao n⁴ᐟ³, a memorija kao n. Rješavanja koja su preskočena, npr. jer ne bi stala u memoriju, i razlog su u tabeli."),
      legend(solvers.map(([, name, role]) => [name, `var(--${role})`, "dot"])),
      logDots(sizes.map((x) => [label(x), solvers.map(([solver, name, role]) => [find(x.name, solver), name, role]).filter(([e]) => e)
        .map(([e, name, role]) => ({ value: e.total_s, colour: `var(--${role})`, ours: e.solver === "ours-cholesky",
          text: format.time(e.total_s) + (e.peak_mb ? `, ${format.bytes(e.peak_mb * 2 ** 20)}` : ""), label: name }))]),
      { tick: (t) => (t < 0 ? `${10 ** (t + 3)} ms` : `${10 ** t} s`) }),
      table([["Mreža"], ["Nepoznatih", 1], ...solvers.map(([, name]) => [name, 1])], sizes.map((x) => [label(x), format.number(x.n),
        ...solvers.map(([solver]) => {
          const e = find(x.name, solver);
          return e ? format.time(e.total_s) + (e.unstable ? "*" : "") + (e.iterations ? `, ${format.number(e.iterations)} it.` : "")
            + (e.peak_mb ? `, ${format.bytes(e.peak_mb * 2 ** 20)}` : "") : why(x.name, solver);
        })]), "Sva vremena, memorija i razlozi; zvjezdica je nestabilno mjerenje"));
  }

  P08.tabs.push({
    id: "cg", title: "CG",
    render(root, m) {
      if (!m || !m.iterative.length) {
        root.append(h("p", { class: "note" }, "Na ovoj mašini još nema CG mjerenja. Pravi ih komanda ", h("code", null, "./run.sh cg"), "."));
        return P08.iterative(root, m);
      }
      const place = h("div"), fill = () => place.replaceChildren(jacobi(m, fill));
      fill();
      root.append(summary(m), place, preconditioners(m), memory(m), why(), growth(m));
      return P08.iterative(root, m);
    },
  });
})();
