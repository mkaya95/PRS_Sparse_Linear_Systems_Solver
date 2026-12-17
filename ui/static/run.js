"use strict";
// Mjerenje: adds a matrix, measures the chosen ones on this computer through run.sh, and shows the output as it comes.

(() => {
  let polling = false;

  const post = (address, body) => getJson(address, {
    method: "POST", headers: { "X-P08": "1", "Content-Type": "application/json" }, body: JSON.stringify(body) });

  function checks(title, items, isChecked, changed, tight) {
    const boxes = items.map(([value, text, note]) => {
      const box = h("input", { type: "checkbox", value, onchange: changed });
      box.checked = isChecked(value);
      return [box, h("label", null, box, text, note ? h("span", { class: "note small" }, note) : null)];
    });
    return { element: h("fieldset", null, h("legend", null, title), h("div", { class: `checks${tight ? " tight" : ""}` }, boxes.map(([, label]) => label))),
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
      after.append(h("p", null, `Rezultati su sačuvani u results/${mine.name}. Otvori: `,
        ran.flatMap((matrix, i) => [i ? ", " : "", h("a", { class: "mono", href: `#matrice/${encodeURIComponent(matrix.name)}` }, matrix.name)])));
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

  function form(options, job, added) {
    const problem = h("p", { class: "problem", role: "alert" }), output = h("div"), command = h("pre", { class: "command" });
    const first = options.matrices.find((x) => x.name === "pegase_8") || options.matrices[0];
    const request = () => ({ matrices: matrices.chosen(), threads: threads.chosen().map(Number), solvers: solvers.chosen(),
      repeat: Number(repeat.value), machine: name.value.trim() });
    const say = () => {
      const r = request();
      command.textContent = `./run.sh bench --matrices ${r.matrices.join(",")} --threads ${r.threads.join(",")} --solvers ${r.solvers.join(",")} `
        + `--repeat ${r.repeat} --machine ${r.machine}`;
    };
    const matrices = checks("Matrice", options.matrices.map((x) => [x.name, x.name, `${format.number(x.megabytes, x.megabytes < 10 ? 1 : 0)} MB`]),
      (other) => other === (added || (first && first.name)), say);
    const threads = checks("Niti", options.threads.map((t) => [String(t), String(t)]), () => true, say, true);
    const solvers = checks("Solveri", options.solvers.map((s) => [s, solverName(s)]), (s) => !/-(md|pnd)$/.test(s), say);
    const repeat = h("input", { type: "number", min: 2, max: 50, value: 4, style: { width: "5em" }, oninput: say });
    const name = h("input", { type: "text", value: options.machine, style: { width: "13em" }, oninput: say });
    const start = h("button", { class: "btn main", type: "button", onclick: async () => {
      problem.textContent = "";
      try {
        await post("api/run", request());
        follow(output, name.value.trim());
      } catch (error) {
        problem.textContent = error.message;
      }
    } }, "Pokreni");
    say();
    if (job) follow(output, options.machine);
    return [
      h("section", null, h("h2", null, "Dodaj matricu"), FORMAT(),
        h("div", { class: "filters" }, upload(problem, (matrix) => P08.open("mjerenje", null, matrix)),
          h("span", { class: "note small" }, `Čuva se u ${options.data_dir}.`))),
      h("section", null, h("h2", null, "Pokreni mjerenje"),
        h("p", null, "Mjeri vremena, pa snimi rad niti. Na kraju su matrice u listi i imaju sve prikaze."),
        options.matrices.length ? matrices.element
          : h("p", { class: "note" }, `U folderu ${options.data_dir} još nema matrica. Preuzima ih ./run.sh setup, a možete dodati i svoju.`),
        threads.element, solvers.element,
        h("div", { class: "filters" }, h("label", null, "Ponavljanja", repeat), h("label", null, "Naziv rezultata", name)),
        h("p", { class: "note small", style: { "margin-bottom": "6px" } }, "Ista mjerenja iz terminala:"), command,
        h("div", { class: "filters", style: { "margin-top": "16px" } }, start,
          h("span", { class: "note small" }, "Prvo pokretanje kompajlira program, što traje par minuta.")),
        problem, output)];
  }

  const FORMAT = () => h("p", null, "Matrica mora biti simetrična ili Hermitska i pozitivno definitna. Može biti "
    + "Matrix Market fajl (.mtx) ili tekst (.txt) sa redovima „red kolona vrijednost“, a kompleksne vrijednosti se pišu kao realni i imaginarni dio.");

  P08.tabs.push({
    id: "mjerenje", title: "Mjerenje",
    async render(root, m, added) {
      const { options, job } = isSaved() ? { options: null, job: null } : await getJson("api/run?options=1&offset=1000000000");
      if (options && !options.why_not) return root.append(...form(options, job, added));
      return root.append(
        h("section", null, h("h2", null, "Mjerenje i nove matrice"),
          h("p", null, options ? options.why_not : "Ovo je sačuvana stranica, bez servera. Mjeriti se može u preuzetom projektu, na Linuxu ili WSL2.")),
        h("section", null, h("h2", null, "Svoja matrica iz terminala"), FORMAT(),
          h("pre", null, ["cp moja.mtx data/", "./run.sh bench  --matrices moja     # vremena svih solvera",
            "./run.sh prikaz --matrices moja     # struktura i snimak niti",
            "./run.sh ui                         # ova stranica, sa novom matricom u listi"].join("\n"))));
    },
  });
})();
