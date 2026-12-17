"use strict";
// Metoda: what each step of the solver does and how the threads share it, and why the order of elimination matters, on a
// mesh small enough to watch. The mesh is computed here, in the browser, by the definition.

(() => {
  let side = 11;

  // The neighbours of every point of a side x side mesh: left, right, up and down.
  const neighbours = (n) => Array.from({ length: n * n }, (_, v) => {
    const row = Math.floor(v / n), col = v % n;
    return new Set([row > 0 && v - n, row < n - 1 && v + n, col > 0 && v - 1, col < n - 1 && v + 1].filter((u) => u !== false));
  });

  // Eliminating a point connects all its remaining neighbours with each other. next(graph, left, step) picks
  // the point. Returns one step per point: the point, its neighbours, and the new connections.
  function eliminate(n, next) {
    const graph = neighbours(n), left = new Set(graph.keys()), steps = [];
    let entries = 0, work = 0;
    while (left.size) {
      const point = next(graph, left, steps.length), around = [...graph[point]], added = [];
      around.forEach((a, i) => {
        graph[a].delete(point);
        for (const b of around.slice(i + 1)) {
          if (graph[a].has(b)) continue;
          graph[a].add(b);
          graph[b].add(a);
          added.push([a, b]);
        }
      });
      left.delete(point);
      entries += 1 + around.length;
      work += (1 + around.length) ** 2;
      steps.push({ point, around, added, entries, work });
    }
    return steps;
  }

  // The middle line of the longer side goes last, the two halves before it, each in the same way.
  function dissection(n) {
    const order = [];
    const split = (top, bottom, left, right) => {
      const [tall, wide] = [bottom - top, right - left];
      if (tall <= 0 || wide <= 0) return;
      if (tall * wide <= 2) {
        for (let r = top; r < bottom; ++r) for (let c = left; c < right; ++c) order.push(r * n + c);
      } else if (wide >= tall) {
        const middle = left + (wide >> 1);
        split(top, bottom, left, middle);
        split(top, bottom, middle + 1, right);
        for (let r = top; r < bottom; ++r) order.push(r * n + middle);
      } else {
        const middle = top + (tall >> 1);
        split(top, middle, left, right);
        split(middle + 1, bottom, left, right);
        for (let c = left; c < right; ++c) order.push(middle * n + c);
      }
    };
    split(0, n, 0, n);
    return order;
  }

  const METHODS = [
    ["Redom", "Red po red mreže, odozgo prema dolje.", (n) => eliminate(n, (graph, left, step) => step)],
    ["Minimalni stepen", "Uvijek tačka sa najmanje susjeda.", (n) => eliminate(n, (graph, left) => {
      let best = -1;
      for (const v of left) if (best < 0 || graph[v].size < graph[best].size) best = v;
      return best;
    })],
    ["Nested dissection", "Prvo polovine, srednja linija zadnja.", (n) => {
      const order = dissection(n);
      return eliminate(n, (graph, left, step) => order[step]);
    }],
  ];

  function panel(n, title, text, steps) {
    let done = steps.length;
    const position = new Map(steps.map((s, i) => [s.point, i]));
    const edges = neighbours(n).flatMap((set, v) => [...set].filter((u) => u > v).map((u) => [v, u]));
    const count = h("div", { class: "count" }), sub = h("div", { class: "note small" });

    const mesh = h("canvas", { class: "smooth square", role: "img", "aria-label": `Mreža, ${title}` });
    const paintMesh = () => {
      const width = mesh.clientWidth, scale = devicePixelRatio || 1;
      if (!width) return;
      mesh.width = mesh.height = Math.round(width * scale);
      const context = mesh.getContext("2d");
      context.scale(scale, scale);
      const gap = width / n, at = (v) => [((v % n) + 0.5) * gap, (Math.floor(v / n) + 0.5) * gap];
      const alive = (v) => position.get(v) >= done;
      const line = ([a, b]) => {
        const [[x1, y1], [x2, y2]] = [at(a), at(b)];
        context.beginPath();
        context.moveTo(x1, y1);
        // A connection along a row or a column is drawn bent, or it would hide behind the points between.
        const straight = x1 === x2 || y1 === y2, length = Math.hypot(x2 - x1, y2 - y1), bend = straight ? Math.min(gap * 0.45, length / 6) : 0;
        context.quadraticCurveTo((x1 + x2) / 2 + (x1 === x2 ? bend : 0), (y1 + y2) / 2 + (y1 === y2 ? bend : 0), x2, y2);
        context.stroke();
      };
      context.lineWidth = 1;
      context.strokeStyle = colour("axis");
      for (const [a, b] of edges) {
        if (!alive(a) || !alive(b)) continue;
        context.beginPath();
        context.moveTo(...at(a));
        context.lineTo(...at(b));
        context.stroke();
      }
      context.strokeStyle = colour("s2");
      context.lineWidth = 1.5;
      context.globalAlpha = 0.75;
      for (const step of steps.slice(0, done)) for (const edge of step.added) if (alive(edge[0]) && alive(edge[1])) line(edge);
      context.globalAlpha = 1;
      const current = done > 0 && done < steps.length ? steps[done - 1] : null;
      const size = Math.max(2.5, gap * 0.2);
      for (let v = 0; v < n * n; ++v) {
        context.beginPath();
        context.arc(...at(v), current && current.point === v ? size * 1.7 : size, 0, 2 * Math.PI);
        const next = current && current.around.includes(v);
        context.fillStyle = colour(current && current.point === v ? "ink" : alive(v) ? (next ? "s2" : "axis") : "ours-1");
        context.fill();
      }
    };
    new ResizeObserver(paintMesh).observe(mesh);

    // L: one pixel per entry.
    const factor = h("canvas", { class: "square", role: "img", "aria-label": `Faktor L, ${title}` });
    factor.width = factor.height = n * n;
    const original = new Set(edges.flatMap(([a, b]) => [`${a},${b}`, `${b},${a}`]));
    const paintFactor = () => {
      const context = factor.getContext("2d");
      context.clearRect(0, 0, n * n, n * n);
      const [own, fill] = [colour("ours-2"), colour("s2")];
      steps.slice(0, done).forEach((step, col) => {
        context.fillStyle = own;
        context.fillRect(col, col, 1, 1);
        for (const v of step.around) {
          context.fillStyle = original.has(`${step.point},${v}`) ? own : fill;
          context.fillRect(col, position.get(v), 1, 1);
        }
      });
    };

    const show = (share) => {
      done = Math.round(share * steps.length);
      const last = done ? steps[done - 1] : { entries: 0, work: 0 };
      count.textContent = `${format.number(last.entries)} nenula u L`;
      sub.textContent = `${format.number(last.work)} operacija`;
      paintMesh();
      paintFactor();
    };
    show(1);
    return { show, element: h("div", { class: "card" }, h("h3", null, title), h("p", { class: "note small" }, text), mesh, count, sub,
      h("div", { style: { height: "12px" } }), factor) };
  }

  function smallMesh(place) {
    const panels = METHODS.map(([title, text, run]) => panel(side, title, text, run(side)));
    const play = player(12, (share) => panels.forEach((p) => p.show(share)),
      (share) => `${Math.round(share * side * side)} od ${side * side} tačaka`);
    place.replaceChildren(
      h("div", { class: "filters", style: { margin: "14px 0 0" } },
        choice([7, 11, 15, 21].map((n) => [n, `${n}×${n}`]), side, (value) => {
          side = value;
          smallMesh(place);
        }, "Veličina mreže")),
      play.element,
      legend([["već eliminisana tačka", "var(--ours-1)", "dot"], ["tačka na redu", "var(--ink)", "dot"],
        ["nova veza, to jest popunjavanje", "var(--s2)", "line"]]),
      h("div", { class: "pictures" }, panels.map((p) => p.element)));
  }

  const STEPS = [
    ["Uređivanje", "Nađe redoslijed eliminacije sa malo popunjavanja: minimalni stepen, a za velike matrice i nested dissection.",
      "Minimalni stepen je sekvencijalan. Nested dissection niti rade zajedno: polovine grafa su nezavisne, "
        + "veliki graf ukrupnjavaju zajedno, a više separatora probaju istovremeno."],
    ["Analiza", "Bez računanja brojeva odredi gdje su nenule faktora, koje kolone čine guste blokove i "
        + "šta od čega zavisi.",
      "Svaka nit dobije svoja podstabla, jer se njihove kolone ne preklapaju."],
    ["Faktorizacija", "Računa A = L·Lᴴ, blok po blok od listova stabla ka korijenu.",
      "Podstabla su nezavisni zadaci. Blok počinje kad se završe svi ispod njega, što prati atomski brojač. "
        + "Velike blokove pri vrhu niti dijele na pločice 192 × 192."],
    ["Rješavanje", "Naprijed kroz L, pa nazad kroz Lᴴ. Isti faktor rješava koliko god desnih strana.",
      "Isto stablo zadataka, prvo od listova ka korijenu, pa od korijena ka listovima."],
  ];

  P08.tabs.push({
    id: "metoda", title: "Metoda",
    render(root) {
      const small = h("div");
      root.append(
        h("section", null, h("h2", null, "Koraci solvera i podjela na niti"),
          h("p", null, "Sparse Cholesky: matrica A se rastavi na L·Lᴴ, pa se sistem riješi sa dva trougaona sistema. "
            + "Rezultat je do zadnjeg bita isti za svaki broj niti."),
          h("div", { class: "scroll" }, h("table", { class: "prose" },
            h("thead", null, h("tr", null, h("th", null, "Korak"), h("th", null, "Šta radi"), h("th", null, "Kako ga niti dijele"))),
            h("tbody", null, STEPS.map(([name, what, how]) =>
              h("tr", null, h("td", null, h("b", null, name)), h("td", null, what), h("td", null, how))))))),
        h("section", null, h("h2", null, "Zašto je redoslijed važan"),
          h("p", null, "Svaka tačka mreže je jedna nepoznata. Kad se nepoznata eliminiše, svi njeni preostali susjedi se međusobno "
            + "povežu, a svaka nova veza je nenula više u faktoru L. Nested dissection uz to ostavlja polovine koje ništa ne dijele, pa ih različite niti rade istovremeno."),
          small));
      smallMesh(small);
      P08.iterative(root);
    },
  });
})();
