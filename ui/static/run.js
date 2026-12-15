"use strict";
// Pokreni: measures chosen matrices on this computer through run.sh and shows the output as it comes.

(() => {
  let polling = false;

  const post = (address, body) => getJson(address, {
    method: "POST", headers: { "X-P08": "1", "Content-Type": "application/json" }, body: JSON.stringify(body) });

  function checks(title, items, isChecked) {
    const boxes = items.map(([value, text, note]) => {
      const box = h("input", { type: "checkbox", value });
      box.checked = isChecked(value);
      return [box, h("label", null, box, text, note ? h("span", { class: "note small" }, note) : null)];
    });
    return { element: h("fieldset", null, h("legend", null, title), h("div", { class: "checks" }, boxes.map(([, label]) => label))),
      chosen: () => boxes.filter(([box]) => box.checked).map(([box]) => box.value) };
  }

  // Follows the job until it ends, also one started before the page was opened.
  async function follow(place, machineName) {
    if (polling) return;
    polling = true;
    const log = h("pre", { class: "log", "aria-label": "Ispis" }), state = h("span", { class: "note" });
    const stop = h("button", { class: "btn", type: "button", onclick: () => post("api/stop", {}) }, "Zaustavi");
    const after = h("div");
    place.replaceChildren(h("div", { class: "filters", style: { margin: 0 } }, state, stop), log, after);
    const names = { running: "Radi", done: "Gotovo", failed: "Nije uspjelo", stopped: "Zaustavljeno" };
    let offset = 0, job = null;
    try {
      do {
        ({ job } = await getJson(`api/run?offset=${offset}`));
        if (!job) return;
        const atEnd = log.scrollTop + log.clientHeight > log.scrollHeight - 30;
        if (job.lines.length) log.append(`${job.lines.join("\n")}\n`);
        if (atEnd) log.scrollTop = log.scrollHeight;
        offset = job.offset;
        state.textContent = `${names[job.state]}: ${job.title}, ${format.time(Math.max(job.elapsed, 1e-3))}`;
        if (job.state === "running") await new Promise((resolve) => { setTimeout(resolve, 700); });
      } while (job.state === "running" && place.isConnected);
      if (job.state === "running") return;
      stop.remove();
      if (job.state !== "done") return;
      await loadData();
      const mine = P08.data.machines.find((m) => m.name === machineName);
      const ran = mine ? mine.matrices.filter((matrix) => job.title.split(", ").includes(matrix.name)) : [];
      if (!ran.length) return;
      P08.state.machine = mine.name;
      P08.state.threads = null;
      after.append(h("h2", null, "Rezultat"), phaseLegend(),
        h("div", { class: "matrices" }, ran.map((matrix) => P08.matrixCard(mine, matrix, Math.max(...threadCounts(mine)), true))),
        h("p", { class: "note", style: { "margin-top": "12px" } }, `Sačuvano u results/${mine.name}. Klik na ime matrice otvara njen prikaz.`));
    } catch (error) {
      state.textContent = error.message;
    } finally {
      polling = false;
    }
  }

  function upload(problem, done) {
    const input = h("input", { type: "file", accept: ".mtx,.txt", hidden: true });
    const button = h("button", { class: "btn", type: "button", onclick: () => input.click() }, "Dodaj svoju matricu");
    input.addEventListener("change", async () => {
      const file = input.files[0];
      if (!file) return;
      button.disabled = true;
      button.textContent = "Slanje…";
      problem.textContent = "";
      try {
        const { matrix } = await getJson(`api/upload?name=${encodeURIComponent(file.name)}`,
          { method: "POST", headers: { "X-P08": "1" }, body: file });
        done(matrix);
      } catch (error) {
        problem.textContent = error.message;
      }
      button.disabled = false;
      button.textContent = "Dodaj svoju matricu";
      input.value = "";
    });
    return [button, input];
  }

  function form(root, options, job, added) {
    const problem = h("p", { class: "problem", role: "alert" }), output = h("div");
    const first = options.matrices.find((x) => x.name === "pegase_8") || options.matrices[0];
    const matrices = checks("Matrice", options.matrices.map((x) => [x.name, x.name, `${format.number(x.megabytes, x.megabytes < 10 ? 1 : 0)} MB`]),
      (name) => name === (added || (first && first.name)));
    const threads = checks("Niti", options.threads.map((t) => [String(t), String(t)]),
      (t) => t === "1" || Number(t) === Math.min(4, options.cores));
    const solvers = checks("Solveri", options.solvers.map((s) => [s, P08.data.labels[s]]), (s) => s !== "eigen-pardiso-md");
    const repeat = h("input", { type: "number", min: 2, max: 50, value: 4, style: { width: "5em" } });
    const name = h("input", { type: "text", value: options.machine, style: { width: "13em" } });
    const start = h("button", { class: "btn main", type: "button", onclick: async () => {
      problem.textContent = "";
      try {
        await post("api/run", { matrices: matrices.chosen(), threads: threads.chosen().map(Number), solvers: solvers.chosen(),
          repeat: Number(repeat.value), machine: name.value.trim() });
        follow(output, name.value.trim());
      } catch (error) {
        problem.textContent = error.message;
      }
    } }, "Pokreni");
    root.append(
      options.matrices.length ? matrices.element
        : h("p", { class: "note" }, `U folderu ${options.data_dir} još nema matrica. Preuzima ih ./run.sh setup, a možete dodati i svoju.`),
      h("div", { class: "filters" }, upload(problem, (matrix) => P08.open("pokreni", null, matrix)),
        h("span", { class: "note small" }, "Matrix Market (.mtx) ili redovi „red kolona vrijednost“ (.txt). Mora biti simetrična ili Hermitska i pozitivno definitna.")),
      threads.element, solvers.element,
      h("div", { class: "filters" }, h("label", null, "Ponavljanja", repeat), h("label", null, "Naziv rezultata", name)),
      h("div", { class: "filters" }, start, h("span", { class: "note small" }, "Prvo pokretanje kompajlira program, što traje par minuta.")),
      problem, output);
    if (job) follow(output, options.machine);
  }

  P08.tabs.push({
    id: "pokreni", title: "Pokreni", filters: [], withoutData: true,
    async render(root, m, added) {
      root.append(h("h2", { style: { "margin-top": 0 } }, "Mjerenje na ovom računaru"));
      if (isSaved()) {
        root.append(h("p", { class: "note" }, "Ovo je sačuvani prikaz. Za pokretanje preuzmite projekat i upišite ", h("code", null, "./run.sh ui"), "."));
        return;
      }
      const { options, job } = await getJson("api/run?options=1&offset=1000000000");
      if (options.why_not) root.append(h("p", { class: "note" }, options.why_not));
      else form(root, options, job, added);
    },
  });
})();
