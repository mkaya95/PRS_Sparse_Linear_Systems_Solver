"use strict";
// Puts the tabs together. The address after # names the tab and the matrix, so a view can be linked to.

(() => {
  const page = document.getElementById("page"), bar = document.getElementById("tabs");
  const { state } = P08;
  let current = "pregled";

  function filters(tab, m) {
    const parts = [];
    const machines = P08.data.machines.filter((x) => x.entries.length);
    if (tab.filters.includes("machine") && machines.length > 1) {
      const select = h("select", { onchange: () => {
        state.machine = select.value;
        state.threads = null;
        render();
      } }, machines.map((x) => h("option", { value: x.name }, x.name)));
      select.value = state.machine;
      parts.push(h("label", null, "Mašina", select));
    }
    const counts = threadCounts(m);
    if (tab.filters.includes("threads") && counts.length > 1) {
      parts.push(h("span", { class: "field" }, "Niti", choice(counts.map((c) => [c, String(c)]), shownThreads(m), (value) => {
        state.threads = value;
        render();
      }, "Broj niti")));
    }
    return parts.length ? h("div", { class: "filters" }, parts) : null;
  }

  async function render(extra) {
    tip.hide();
    const tab = P08.tabs.find((t) => t.id === current) || P08.tabs[0];
    bar.replaceChildren(...P08.tabs.map((t) => h("button", { type: "button", role: "tab", "aria-selected": String(t === tab),
      onclick: () => P08.open(t.id) }, t.title)));
    const m = machine(), root = h("div");
    page.replaceChildren(root);
    const measured = m && m.entries.length > 0;
    if (!measured && tab.filters.length) {
      root.append(h("p", { class: "note" }, m && m.error ? m.error : "Još nema rezultata. Pravi ih komanda ",
        m && m.error ? "" : h("code", null, "./run.sh bench --quick")));
      return;
    }
    if (tab.filters.length) root.append(filters(tab, m) || "");
    try {
      await tab.render(root, m, extra);
    } catch (error) {
      root.append(h("p", { class: "problem" }, `Prikaz nije uspio: ${error.message}`));
      throw error;
    }
  }

  // extra goes to the tab as it is.
  P08.open = (id, matrix, extra) => {
    if (matrix) state.matrix = matrix;
    const address = `#${id}${id === "matrice" && state.matrix ? `/${encodeURIComponent(state.matrix)}` : ""}`;
    const moved = id !== current;
    current = id;
    if (location.hash !== address) history.pushState(null, "", address);
    render(extra);
    if (moved) scrollTo(0, 0);
  };

  function readAddress() {
    const [id, matrix] = location.hash.slice(1).split("/");
    current = P08.tabs.some((t) => t.id === id) ? id : "pregled";
    if (matrix) state.matrix = decodeURIComponent(matrix);
  }

  addEventListener("popstate", () => {
    readAddress();
    render();
  });
  // Canvases are painted with the colours of the theme.
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => render());

  loadData().then(() => {
    readAddress();
    return render();
  }).catch((error) => {
    page.replaceChildren(h("p", { class: "problem" }, `Rezultati se ne mogu učitati: ${error.message}`));
    throw error;
  });
})();
