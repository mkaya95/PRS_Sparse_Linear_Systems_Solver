"use strict";
// Puts the page together: the parts in the bar on top, the list of matrices, and the address. What is after # names the
// part and the matrix, so every view can be linked to.

(() => {
  const page = document.getElementById("page"), bar = document.getElementById("tabs");
  const list = document.getElementById("list"), where = document.getElementById("where");
  const { state } = P08;
  const ORDERS = [["size", "po veličini"], ["gain", "po ubrzanju"], ["name", "po imenu"]];
  const GROUPS = ["Elektroenergetske mreže", "SuiteSparse", "Ostale"];
  let current = "matrice", wanted = "", order = "size", extra = null;

  // ---------- the list ----------

  // All matrices that are measured on the chosen machine or drawn on any.
  function matrices() {
    const m = machine(), measured = m ? m.matrices : [], names = new Set(measured.map((x) => x.name));
    const drawn = new Set(P08.data.machines.flatMap((other) => other.views).map(matrixName).filter((name) => !names.has(name)));
    return [...measured, ...[...drawn].map((name) => ({ name }))].map((x) => {
      const ours = m ? m.entries.filter((e) => e.matrix === x.name && e.solver === "ours-cholesky" && solved(e)) : [];
      const one = ours.find((e) => e.threads === 1), facts = P08.data.facts[x.name];
      return { ...x, group: GROUPS[!facts ? 2 : facts.professor ? 0 : 1],
        gain: one && ours.length > 1 ? Math.max(...ours.map((e) => one.total_s / e.total_s)) : null };
    });
  }

  // A small picture of A from the blocks of its lower triangle (ui/data.py).
  function thumbnail(name) {
    const file = fileName(name), from = [machine(), ...P08.data.machines].find((m) => m && m.thumbs[file]);
    const canvas = h("canvas", { width: 1, height: 1, "aria-hidden": "true" });
    if (!from) return canvas;
    const cells = from.thumbs[file], size = Math.round((Math.sqrt(8 * cells.length + 1) - 1) / 2);
    canvas.width = canvas.height = size;
    const context = canvas.getContext("2d");
    context.fillStyle = colour("accent");
    for (let row = 0, k = 0; row < size; ++row) {
      for (let col = 0; col <= row; ++col, ++k) {
        const level = cells.charCodeAt(k) - 48;
        if (!level) continue;
        context.globalAlpha = 0.25 + level / 12;
        context.fillRect(col, row, 1, 1);
        if (row !== col) context.fillRect(row, col, 1, 1);
      }
    }
    return canvas;
  }

  function groupsOf(found) {
    const compare = { size: (a, b) => (a.n || 0) - (b.n || 0), gain: (a, b) => (b.gain || 0) - (a.gain || 0),
      name: (a, b) => a.name.localeCompare(b.name) }[order];
    const shown = GROUPS.filter((group) => found.some((x) => x.group === group));
    if (!shown.length) return [h("p", { class: "note small", style: { padding: "8px 16px" } }, "Nema takve matrice.")];
    return shown.flatMap((group, i) => [
      h("h3", null, group, i === 0 ? h("span", null, "ubrzanje") : null),
      ...found.filter((x) => x.group === group).sort(compare).map((x) =>
        h("a", { href: `#matrice/${encodeURIComponent(x.name)}`, "aria-current": x.name === state.matrix ? "true" : null },
          thumbnail(x.name), h("span", { class: "name" }, x.name, h("small", null, x.n ? `${format.number(x.n)} redova` : "samo prikaz")),
          h("span", { class: "gain" }, x.gain ? format.ratio(x.gain) : "")))]);
  }

  function paintList() {
    const all = matrices(), groups = h("div");
    const fill = () => groups.replaceChildren(...groupsOf(all.filter((x) => x.name.toLowerCase().includes(wanted.toLowerCase()))));
    const search = h("input", { type: "search", placeholder: "Traži", value: wanted, "aria-label": "Traži matricu", oninput: () => {
      wanted = search.value;
      fill();
    } });
    const sort = h("select", { "aria-label": "Redoslijed", onchange: () => {
      order = sort.value;
      fill();
    } }, ORDERS.map(([value, text]) => h("option", { value }, text)));
    sort.value = order;
    const top = list.scrollTop;
    list.replaceChildren(h("div", { class: "find" }, search, sort), groups, h("a", { class: "add", href: "#mjerenje" }, "Dodaj svoju matricu"));
    fill();
    list.scrollTop = top;
  }

  // On a small screen the list opens above the matrix.
  P08.toggleList = () => {
    list.classList.toggle("open");
    scrollTo(0, 0);
  };

  // ---------- the page ----------

  function paintMachine() {
    const machines = P08.data.machines.filter((x) => x.entries.length);
    if (machines.length < 2) return where.replaceChildren(machines.length ? machines[0].name : "");
    const select = h("select", { onchange: () => {
      state.machine = select.value;
      state.threads = null;
      P08.render();
    } }, machines.map((x) => h("option", { value: x.name }, x.name)));
    select.value = state.machine;
    return where.replaceChildren(h("label", null, "Mašina ", select));
  }

  P08.render = async () => {
    tip.hide();
    const tab = P08.tabs.find((t) => t.id === current), names = matrices().map((x) => x.name);
    if (!names.includes(state.matrix)) state.matrix = names.includes("pegase_8") ? "pegase_8" : names.find(viewSource) || names[0] || null;
    bar.replaceChildren(...P08.tabs.map((t) => h("a", { href: `#${t.id}`, "aria-current": t === tab ? "page" : null }, t.title)));
    document.title = `${tab.list && state.matrix ? state.matrix : tab.title} – ssolve`;
    paintMachine();
    list.hidden = !tab.list;
    if (tab.list) paintList();
    const root = h("div"), given = extra;
    extra = null;
    page.replaceChildren(root);
    if (tab.list && !state.matrix) {
      return root.append(h("p", { class: "note" }, "Još nema nijedne matrice. Mjeri ih komanda ", h("code", null, "./run.sh bench --quick")));
    }
    try {
      return await tab.render(root, machine(), given);
    } catch (error) {
      root.append(h("p", { class: "problem" }, `Prikaz nije uspio: ${error.message}`));
      throw error;
    }
  };

  // given goes to the part as it is.
  P08.open = (id, matrix, given) => {
    extra = given;
    const address = `#${id}${matrix ? `/${encodeURIComponent(matrix)}` : ""}`;
    if (location.hash === address) P08.render();
    else location.hash = address;
  };

  function readAddress() {
    const [id, matrix] = location.hash.slice(1).split("/");
    current = P08.tabs.some((t) => t.id === id) ? id : "matrice";
    if (matrix) state.matrix = decodeURIComponent(matrix);
  }

  addEventListener("hashchange", () => {
    readAddress();
    list.classList.remove("open");
    P08.render();
    scrollTo(0, 0);
  });
  // Canvases are painted with the colours of the theme.
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => P08.render());

  loadData().then(() => {
    readAddress();
    return P08.render();
  }).catch((error) => {
    page.replaceChildren(h("p", { class: "problem" }, `Rezultati se ne mogu učitati: ${error.message}`));
    throw error;
  });
})();
