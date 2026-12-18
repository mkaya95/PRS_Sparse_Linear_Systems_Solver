"use strict";
// Matrice: everything about one matrix. How much the threads speed it up, what each of them does, what the matrix and
// its factor look like, what the order of elimination changes, and how long other solvers take.

(() => {
  const ORDERINGS = { natural: "bez uređivanja", "minimum-degree": "minimalni stepen", "nested-dissection": "nested dissection" };
  const MEASURES = [["speedup", "Ubrzanje"], ["efficiency", "Efikasnost"], ["time", "Vrijeme"]];
  const PARTS = [["total_s", "Ukupno"], ["analyze_s", "Analiza"], ["factor_s", "Faktorizacija"], ["solve_s", "Rješavanje"]];
  const SERIES = [["ours-cholesky", "s1"], ["eigen-pardiso", "s2"], ["eigen-cholmod", "s3"]];
  const picked = { measure: "speedup", part: "total_s" };

  const ofMatrix = (m, name, solver) => (m ? m.entries : []).filter((e) => e.matrix === name && e.solver === solver && solved(e))
    .sort((a, b) => a.threads - b.threads);
  const section = (id, title, text, ...content) => h("section", { id }, h("h2", null, title), text ? h("p", null, text) : null, ...content);
  const missing = (text, command) => h("p", { class: "note" }, text, " ", h("code", null, command));

  // ---------- speed-up ----------

  // What part of the work would have to be sequential for this speed-up (A. Karp, H. Flatt, CACM 33(5), 1990).
  const sequentialPart = (speedup, threads) => Math.max(0, (1 / speedup - 1 / threads) / (1 - 1 / threads));

  function speedChart(m, name) {
    const { measure, part } = picked;
    const value = { speedup: (one, e) => one[part] / e[part], efficiency: (one, e) => one[part] / e[part] / e.threads, time: (one, e) => e[part] }[measure];
    const series = SERIES.map(([solver, role]) => {
      const list = ofMatrix(m, name, solver), one = list.find((e) => e.threads === 1);
      return one && list.length > 1
        ? { name: shortName(solver), colour: `var(--${role})`, points: list.map((e) => [e.threads, value(one, e)]) } : null;
    }).filter(Boolean);
    if (!series.length) return h("p", { class: "note" }, "Mjerena je samo jedna nit.");
    return lineChart(series, {
      ideal: { speedup: (t) => t, efficiency: () => 1, time: null }[measure],
      most: measure === "efficiency" ? 1 : 0,
      yFormat: { speedup: format.ratio, efficiency: format.percent, time: format.time }[measure],
      label: `${name}: ${MEASURES.find(([key]) => key === measure)[1].toLowerCase()} po broju niti`,
    });
  }

  // One row for every number of threads.
  function timings(list, threads) {
    const one = list.find((e) => e.threads === 1), longest = Math.max(...list.map((e) => e.total_s));
    return h("div", { class: "scroll" }, h("table", { class: "timing" },
      h("thead", null, h("tr", null, h("th", { class: "num" }, "Niti"), h("th", null, "Vrijeme"), h("th", { class: "num" }, "Ubrzanje"),
        h("th", { class: "num" }, "Efikasnost"), h("th", { class: "num", title: "sekvencijalni dio po Karp–Flattu" }, "Sekv. dio"))),
      h("tbody", null, list.map((e) => h("tr", { class: e.threads === threads ? "chosen" : null },
        h("td", { class: "num" }, String(e.threads)), h("td", { class: "wide" }, timeBar(e, longest)),
        h("td", { class: "num" }, format.ratio(one.total_s / e.total_s)),
        h("td", { class: "num" }, format.percent(one.total_s / e.total_s / e.threads)),
        h("td", { class: "num" }, e.threads > 1 ? format.percent(sequentialPart(one.total_s / e.total_s, e.threads)) : ""))))));
  }

  // Which phase keeps the solver from the ideal speed-up.
  function behindIdeal(one, now, threads) {
    if (!(now.total_s > one.total_s / threads)) return null;
    return h("p", { class: "small note" }, `Idealno bi sa ${format.threads(threads)} trajalo ${format.time(one.total_s / threads)}. `
      + "Sekvencijalni dio je po Karp–Flattu: koliki bi dio posla morao ići na jednoj niti da se dobije ovo ubrzanje.");
  }

  function speed(m, name, threads) {
    const list = ofMatrix(m, name, "ours-cholesky"), one = list.find((e) => e.threads === 1), now = list.find((e) => e.threads === threads);
    if (!one) {
      const failed = m && m.entries.find((e) => e.matrix === name && e.solver === "ours-cholesky" && e.reason);
      return section("ubrzanje", "Ubrzanje", "", failed
        ? h("p", { class: "note" }, `Na ovoj mašini nije riješena: ${failed.reason.replace(/(\d)\.(\d)/g, "$1,$2")}.`)
        : missing("Ova matrica nije mjerena. Mjeri je", `./run.sh bench --matrices ${name}`));
    }
    const place = h("div"), pick = h("div", { class: "filters" });
    const fill = () => {
      const set = (key) => (value) => {
        picked[key] = value;
        fill();
      };
      pick.replaceChildren(choice(MEASURES, picked.measure, set("measure"), "Mjera"), choice(PARTS, picked.part, set("part"), "Dio solvera"));
      place.replaceChildren(speedChart(m, name));
    };
    fill();
    return section("ubrzanje", "Ubrzanje", "Cijeli posao za jednu desnu stranu (analiza, faktorizacija i rješavanje), "
      + "ili samo jedna faza. Naš solver i Eigenove biblioteke, svaki prema sebi na jednoj niti.",
      h("div", { class: "sides" },
        h("div", null, pick, place),
        h("div", null, timings(list, threads),
          h("div", { style: { margin: "12px 0" } }, legend(PHASES.map(([, phase], i) => [phase, phaseColours(true)[i]]))),
          threads > 1 && now ? behindIdeal(one, now, threads) : null)));
  }

  // ---------- what the matrix looks like ----------

  const cellOf = (cells, row, col) => cells.charCodeAt((row * (row + 1)) / 2 + col) - 48;

  // Paints a lower triangle of blocks, and its mirror image if symmetric. colourOf(row, col, level) gives a colour.
  function paintCells(canvas, grid, cells, symmetric, colourOf) {
    canvas.width = canvas.height = grid;
    const context = canvas.getContext("2d"), image = context.createImageData(grid, grid);
    const put = (row, col, c) => image.data.set([...c, 255], 4 * (row * grid + col));
    for (let row = 0; row < grid; ++row) {
      for (let col = 0; col <= row; ++col) {
        const level = cellOf(cells, row, col);
        if (!level) continue;
        const c = colourOf(row, col, level);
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
      const [row, col] = [at(event.clientY - box.top, box.height), at(event.clientX - box.left, box.width)];
      if (col > row && !symmetric) return tip.hide();
      const level = cellOf(cells, Math.max(row, col), Math.min(row, col));
      const range = (k) => `${format.number(Math.ceil(k * side) + 1)} – ${format.number(Math.ceil((k + 1) * side))}`;
      const amount = !level ? "prazno" : side <= 1 || level === 9 ? "puno" : level === 1 ? "par nenula"
        : `oko ${format.short(side ** (2 * (level - 0.5) / 8))} nenula`;
      return tip.show(event, level && isFill(Math.max(row, col), Math.min(row, col)) ? "popunjavanje" : "",
        [{ value: amount }, { value: range(row), label: "redovi" }, { value: range(col), label: "kolone" }]);
    });
    canvas.addEventListener("pointerleave", tip.hide);
    return h("figure", null, h("figcaption", null, h("h3", null, title), h("span", null, text)), canvas);
  }

  const usedOrdering = (view) => view.orderings.find((o) => o.name === view.ordering);
  const growth = (view) => usedOrdering(view).nnz_l / ((view.nnz + view.n) / 2);

  function structure(view) {
    const side = format.number(Math.ceil(view.n / view.grid));
    return section("struktura", "Struktura", "Solver prvo promijeni redoslijed redova, pa tek onda računa faktor L. "
      + `Jedan kvadratić je blok od ${side} × ${side} elemenata.`,
    h("div", { class: "legend" },
      h("span", null, h("i", { class: "ramp entries" }), "od jedne nenule do punog bloka"),
      h("span", null, h("i", { class: "ramp fill" }), "popunjavanje: nule matrice koje u L postaju nenule")),
    h("div", { class: "pictures" },
      picture(view, view.a, "Matrica A", "redoslijed iz fajla", true),
      picture(view, view.ordered, "Uređena matrica", ORDERINGS[view.ordering], true),
      picture(view, view.factor, "Faktor L", `${format.digits3(growth(view))}× više nenula nego donji trougao A`, false,
        (row, col) => cellOf(view.ordered, row, col) === 0)));
  }

  // ---------- orderings ----------

  function orderings(view) {
    const most = (key) => Math.max(...view.orderings.map((o) => o[key]));
    const bar = (o, key) => h("div", { class: "bar" }, h("i", { style: { width: `${(62 * o[key]) / most(key)}%`,
      background: `var(--${o.name === view.ordering ? "ours-2" : "other-1"})` } }), h("b", null, format.short(o[key])));
    const limit = (o) => (o.chain_tiles ? format.ratio(o.work / o.chain_tiles) : "");
    const fewer = view.vertices < 0.9 * view.n ? ` Uređuje se ${format.number(view.vertices)} čvorova umjesto ${
      format.number(view.n)} redova, jer mnogi redovi imaju istu strukturu.` : "";
    return section("redoslijed", "Redoslijed eliminacije",
      `Rješenje je isto, a redoslijed određuje koliko ima posla i koliko od njega može ići istovremeno.${fewer}`,
      h("div", { class: "scroll" }, h("table", { class: "timing" },
        h("thead", null, h("tr", null, h("th", null, "Redoslijed"), h("th", null, "Nenula u L"), h("th", null, "Operacija"),
          h("th", { class: "num" }, "Najveće moguće ubrzanje"))),
        h("tbody", null, view.orderings.map((o) => h("tr", { class: o.name === view.ordering ? "chosen" : null },
          h("td", null, ORDERINGS[o.name]), h("td", { style: { width: "32%" } }, bar(o, "nnz_l")),
          h("td", { style: { width: "32%" } }, bar(o, "flops")), h("td", { class: "num" }, limit(o))))))),
      view.mesh ? separators(view) : null);
  }

  // Which points are left for last on a regular mesh: the more columns depend on one, the darker.
  function separators(view) {
    const n = view.mesh.side, levels = ramp("ramp-lo", "ramp-hi", 12);
    return h("div", { class: "pictures", style: { "max-width": "760px" } }, ["minimum-degree", "nested-dissection"].map((key) => {
      const codes = view.mesh[key], title = `Mreža ${n} × ${n}, ${ORDERINGS[key]}`;
      const canvas = h("canvas", { class: "square", width: n, height: n, role: "img", "aria-label": title });
      const context = canvas.getContext("2d"), image = context.createImageData(n, n), most = Math.floor(Math.log2(view.n));
      for (let v = 0; v < n * n; ++v) {
        image.data.set([...levels[Math.min(11, Math.max(0, codes.charCodeAt(v) - 48 - (most - 11)))], 255], 4 * v);
      }
      context.putImageData(image, 0, 0);
      return h("figure", null, h("figcaption", null, h("h3", null, title), h("span", null, "tamnije tačke se eliminišu kasnije")), canvas);
    }));
  }

  // ---------- other solvers ----------

  function comparison(m, name, threads) {
    const rows = (m ? m.entries : []).filter((e) => e.matrix === name && (e.threads === 1 || e.threads === threads));
    if (!rows.length) return null;
    const done = rows.filter(solved).sort((a, b) => a.total_s - b.total_s), longest = Math.max(...done.map((e) => e.total_s));
    const reason = (e) => [P08.data.statuses[e.status] || e.status, (e.reason || "").replace(/(\d)\.(\d)/g, "$1,$2")].filter(Boolean).join(": ");
    return section("poredjenje", "Poređenje", "Ista matrica, ista desna strana i iste opcije kompajlera. Od najbržeg do najsporijeg.",
      phaseLegend(),
      h("div", { class: "scroll", style: { "margin-top": "8px" } }, h("table", { class: "timing" },
        h("thead", null, h("tr", null, h("th", null, "Solver"), h("th", { class: "num" }, "Niti"), h("th", null, "Vrijeme"),
          h("th", { class: "num" }, "Rezidual"), h("th", { class: "num" }, "Greška rješenja"))),
        h("tbody", null, done.map((e) => h("tr", { class: e.solver === "ours-cholesky" ? "ours" : null },
          h("td", null, solverName(e.solver)), h("td", { class: "num" }, String(e.threads)), h("td", { class: "wide" }, timeBar(e, longest)),
          h("td", { class: "num" }, format.power(e.rel_residual)), h("td", { class: "num" }, format.power(e.fwd_error)))),
        rows.filter((e) => !solved(e)).map((e) => h("tr", null, h("td", null, solverName(e.solver)), h("td", { class: "num" }, String(e.threads)),
          h("td", { colspan: 3 }, h("span", { class: "why" }, reason(e)))))))),
      h("p", { class: "note small", style: { "margin-top": "12px" } }, "Rezidual je ‖b − Ax‖ / ‖b‖, a greška ‖x − x₀‖ / ‖x₀‖ prema poznatom rješenju x₀. "
        + `Rezultat se prihvata ako je rezidual ispod ${format.ten(-10)}.`));
  }

  // ---------- the page ----------

  const IN_PHASE = { analiza: "u analizi", faktorizacija: "u faktorizaciji", "rješavanje": "u rješavanju" };
  const withThreads = (count) => (count === 1 ? "na jednoj niti" : `sa ${format.threads(count)}`);

  // What the matrix is and what the measurement says about it, in a few sentences.
  function lede(m, name, threads, complex, known) {
    const out = [];
    if (complex !== undefined) {
      out.push(h("p", { class: "lead" }, `${complex ? "Kompleksna Hermitska" : "Realna simetrična"} pozitivno definitna matrica`
        + (known.kind ? `: ${known.kind}.` : ".")));
    }
    const list = ofMatrix(m, name, "ours-cholesky"), one = list.find((e) => e.threads === 1);
    const now = list.find((e) => e.threads === threads) || one;
    if (!now) return out;
    const said = [`${withThreads(now.threads).replace(/^./, (c) => c.toUpperCase())} naš solver riješi sistem za `,
      h("b", null, format.time(now.total_s))];
    const versus = now.versus, other = versus && entry(m, name, versus.solver, versus.threads);
    if (other) {
      said.push(`, a najbrži Eigenov, ${libraryName(versus.solver)} ${withThreads(versus.threads)}, za ${format.time(other.total_s)}. `,
        versus.ratio >= 1.03 ? h("b", null, `Naš je ${format.digits3(versus.ratio)} puta brži.`)
          : versus.ratio > 0.97 ? "Praktično su izjednačeni." : `Eigenov je ${format.digits3(1 / versus.ratio)} puta brži.`);
    } else said.push(".");
    out.push(h("p", { class: "lead" }, ...said));
    if (one && now.threads > 1) {
      const gain = one.total_s / now.total_s;
      const late = PHASES.map(([key, phase]) => [phase, now[key] - one[key] / now.threads]).sort((a, b) => b[1] - a[1]);
      const gap = late.reduce((sum, [, seconds]) => sum + Math.max(0, seconds), 0);
      out.push(h("p", { class: "lead" }, `Od jedne do ${format.threads(now.threads)} ubrzanje je ${format.ratio(gain)}, `
        + `a efikasnost ${format.percent(gain / now.threads)}.`
        + (gap > 0 ? ` Od vremena koje fali do idealnog ubrzanja, ${format.percent(late[0][1] / gap)} se izgubi ${IN_PHASE[late[0][0]]}.` : "")));
    }
    return out;
  }

  function facts(measured, view) {
    const n = view ? view.n : measured.n, nnz = view ? view.nnz : measured.nnz, items = [];
    if (n) items.push(["Redova", format.number(n)], ["Nenula u A", format.number(nnz)]);
    if (view) {
      const used = usedOrdering(view);
      items.push(["Nenula po redu", `${view.row_nnz[0]} – ${format.number(view.row_nnz[1])}`],
        ["Nenula u L", `${format.short(used.nnz_l)} (${format.digits3(growth(view))}×)`],
        ["Operacija", format.short(used.flops)],
        ["Faktor u memoriji", format.bytes(view.factor_bytes)],
        ["Redoslijed", ORDERINGS[view.ordering]], ["Faktorizacija", view.kind === "simple" ? "red po red" : "po gustim blokovima"]);
    }
    return h("dl", { class: "facts" }, items.map(([name, value]) => h("div", null, h("dt", null, name), h("dd", null, value))));
  }

  function execution(view, threads, name) {
    const [id, title] = ["izvrsavanje", "Izvršavanje po nitima"];
    if (!view) return section(id, title, "", missing("Snimka još nema. Pravi ga", `./run.sh prikaz --matrices ${name}`));
    if (!view.runs) return section(id, title, "Faktor ove matrice ne staje u memoriju računara na kojem je napravljen prikaz, pa snimka nema.");
    return section(id, title, `Snimak jedne stvarne faktorizacije na procesoru ${view.cpu}.`
      + (view.kind === "simple" ? " Ovako malu matricu solver inače računa red po red, a ovdje se vidi podjela po blokovima." : ""),
    P08.execution(view, threads));
  }

  async function show(root, m, name) {
    const { state } = P08, known = P08.data.facts[name] || {};
    const measured = (m ? m.matrices : []).find((x) => x.name === name);
    let view = null, problem = null;
    try {
      view = await loadView(name);
    } catch (error) {
      problem = h("p", { class: "problem" }, error.message);
    }
    if (state.matrix !== name || !root.isConnected) return;  // another one was picked meanwhile
    const counts = measured ? threadCounts(m) : view && view.runs ? view.runs.map((r) => r.threads) : [];
    const threads = counts.includes(state.threads) ? state.threads : counts[counts.length - 1] || 1;
    const complex = view ? view.complex : measured && measured.complex;
    const sections = [speed(m, name, threads), execution(view, threads, name), view ? structure(view) : null,
      view ? orderings(view) : null, comparison(m, name, threads)].filter(Boolean);
    const pickThreads = counts.length > 1 ? choice(counts.map((c) => [c, String(c)]), threads, (value) => {
      state.threads = value;
      const top = scrollY;
      P08.render().then(() => scrollTo(0, top));
    }, "Broj niti") : null;
    if (pickThreads) pickThreads.className = "threads";
    root.replaceChildren(
      h("div", { class: "head" },
        h("div", { class: "first" }, h("h1", null, name),
          h("button", { class: "btn pick", type: "button", onclick: () => P08.toggleList() }, "Druga matrica"),
          pickThreads ? h("div", { class: "field" }, "Niti", pickThreads) : null),
        h("nav", { "aria-label": "Dijelovi prikaza matrice" }, sections.map((s) =>
          h("a", { href: `#${s.id}`, onclick: (event) => {
            event.preventDefault();  // the address names the matrix, not the section
            s.scrollIntoView({ behavior: "smooth" });
          } }, s.querySelector("h2").textContent)))),
      h("div", { class: "intro" },
        h("div", null, lede(m, name, threads, complex, known),
          known.page ? h("p", { class: "source note" }, "Izvor: ", h("a", { href: known.page, target: "_blank", rel: "noreferrer" },
            "SuiteSparse Matrix Collection")) : null),
        measured || view ? facts(measured || {}, view) : ""),
      problem || "", h("div", { class: "part" }, sections));
  }

  P08.tabs.push({ id: "matrice", title: "Matrice", list: true, render: (root, m) => show(root, m, P08.state.matrix) });
})();
