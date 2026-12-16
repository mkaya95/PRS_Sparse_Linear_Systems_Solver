"use strict";
// Grijanje: a flat in winter, heated live. Every picture is the solution of one sparse linear system, computed by our
// solver on this computer (apps/heat.cpp). Without the server a recording of the same simulation is shown.

(() => {
  const NX = Math.round(FLAT.width / FLAT.cell), NY = Math.round(FLAT.height / FLAT.cell);
  const STEP = 20;  // seconds in one step, as in apps/heat_model.hpp
  const STEPS = 3;  // in every picture. With 30 pictures a second, half an hour of the flat passes in one second.
  const BRUSH = 0.125;  // metres
  const clamp = (v, low, high) => Math.max(low, Math.min(high, v));
  const celsius = (t, digits = 1) => `${format.number(t, digits)} °C`;

  // Below and above the target, with grey at the target itself.
  const SCALE = [[-24, [14, 48, 104]], [-10, [37, 110, 200]], [-4, [140, 187, 238]], [-0.8, [226, 232, 238]], [0.8, [240, 234, 228]],
    [3, [250, 190, 140]], [8, [226, 96, 34]], [20, [140, 36, 6]]];
  function paintTable(target) {  // for hundredths of a degree from -60 to 100 °C, in steps of 0.1
    const table = new Uint8Array(1601 * 3);
    for (let i = 0; i <= 1600; ++i) {
      const off = clamp(i / 10 - 60 - target, SCALE[0][0], SCALE[SCALE.length - 1][0]);
      const k = clamp(SCALE.findIndex(([at]) => at >= off), 1, SCALE.length - 1);
      const [[a, from], [b, to]] = [SCALE[k - 1], SCALE[k]];
      for (let c = 0; c < 3; ++c) table[3 * i + c] = from[c] + ((off - a) / (b - a)) * (to[c] - from[c]);
    }
    return table;
  }

  // ---------- the plan ----------

  const fresh = () => ({
    openings: FLAT.openings.map((o) => ({ ...o })), heaters: FLAT.heaters.map((r) => ({ ...r })),
    insulated: false, ...FLAT.climate, drawn: new Map(),
  });

  function letters(flat) {
    const cells = new Uint8Array(NX * NY).fill(46);  // "."
    const put = ([x, y, width, height], letter) => {
      const [x0, y0, x1, y1] = [x, y, x + width, y + height].map((v) => Math.round(v / FLAT.cell));
      for (let row = y0; row < y1; ++row) cells.fill(letter.charCodeAt(0), row * NX + x0, row * NX + x1);
    };
    FLAT.shell.forEach((r) => put(r, "w"));
    FLAT.inside.forEach((r) => put(r, "a"));
    FLAT.walls.forEach((r) => put(r, "i"));
    flat.drawn.forEach((letter, i) => { if (cells[i] === 97 || cells[i] === 105) cells[i] = letter; });
    flat.openings.forEach((o) => put(o.area, o.kind === "window" ? (o.open ? "G" : "g") : o.open ? "a" : "d"));
    return cells;
  }

  // ---------- the solver ----------

  // Answers with the line of JSON and, after it, the temperatures in hundredths of a degree.
  async function ask(request) {
    const response = await fetch("api/heat", { method: "POST", headers: { "X-P08": "1" }, body: JSON.stringify(request) });
    const bytes = await response.arrayBuffer();
    if (!response.ok) {
      const error = new Error(JSON.parse(new TextDecoder().decode(bytes)).error);
      error.missing = response.status === 503;
      throw error;
    }
    const end = new Uint8Array(bytes).indexOf(10) + 1;
    const said = JSON.parse(new TextDecoder().decode(bytes.slice(0, end)));
    return { ...said, field: said.bytes ? new Int16Array(bytes.slice(end)) : null };
  }
  const askPlan = (flat, cells) => ask({ do: "plan", nx: NX, ny: NY, cell: FLAT.cell,
    wall: FLAT.outer_wall[flat.insulated ? "insulated" : "bare"], plan: new TextDecoder().decode(cells) });
  const heaterOf = ({ x, y, width, height, watts }) => ({ x, y, width, height, watts });

  // ---------- the picture ----------

  // change(what) is called after the user changes the flat. Without it the plan is only a picture.
  function picture(flat, change) {
    const canvas = h("canvas", { class: "smooth", width: NX, height: NY, "aria-hidden": "true" });
    const context = canvas.getContext("2d"), image = context.createImageData(NX, NY);
    const drawing = svg("svg", { viewBox: `0 0 ${FLAT.width} ${FLAT.height}`, role: "group", "aria-label": "Tlocrt stana" });
    const box = h("div", { class: `flat${change ? "" : " still"}` }, canvas, drawing);
    let field = null, cells = letters(flat), chosen = change ? 0 : -1, marks = [], table = paintTable(flat.target);

    function paint() {
      if (!field) return;
      const data = image.data, dark = matchMedia("(prefers-color-scheme: dark)").matches;
      const wall = dark ? [205, 205, 205] : [44, 48, 54], door = dark ? [150, 120, 90] : [150, 112, 74];
      for (let i = 0; i < field.length; ++i) {
        const cell = cells[i], at = 4 * i;
        if (cell === 46) {
          data[at + 3] = 0;
          continue;
        }
        const t = 3 * clamp(Math.round(field[i] / 10) + 600, 0, 1600);
        // Walls keep a little of the colour, so that the heat inside them can be seen.
        const over = cell === 119 || cell === 105 ? wall : cell === 100 ? door : cell === 103 ? [200, 224, 240] : null;
        const part = over ? 0.78 : 0;
        // A thin line at every whole degree.
        const line = !over && (Math.floor(field[i] / 100) !== Math.floor(field[i + 1] / 100)
          || Math.floor(field[i] / 100) !== Math.floor(field[i + NX] / 100)) && cells[i + 1] === cell && cells[i + NX] === cell ? 0.86 : 1;
        for (let c = 0; c < 3; ++c) data[at + c] = line * (part * (over ? over[c] : 0) + (1 - part) * table[t + c]);
        data[at + 3] = 255;
      }
      context.putImageData(image, 0, 0);
      labels.forEach(([mean, room]) => { mean.textContent = celsius(average(room.area)); });
    }

    function average([x, y, width, height]) {
      let sum = 0, count = 0;
      const [x0, y0, x1, y1] = [x, y, x + width, y + height].map((v) => Math.round(v / FLAT.cell));
      for (let row = y0; row < y1; row += 2) {
        for (let i = row * NX + x0; i < row * NX + x1; i += 2) if (cells[i] === 97) { sum += field[i]; ++count; }
      }
      return count ? sum / count / 100 : flat.outside;
    }

    const labels = FLAT.rooms.map((room) => {
      const [x, y, width, height] = room.area, mean = svg("tspan", { x: x + width / 2, dy: 0.34, class: "degrees" });
      const name = svg("tspan", { x: x + width / 2 });
      name.textContent = room.name;
      return [mean, room, svg("text", { x: x + width / 2, y: y + height / 2 - 0.1 }, name, mean)];
    });

    const place = (event) => {
      const area = drawing.getBoundingClientRect();
      return [((event.clientX - area.left) / area.width) * FLAT.width, ((event.clientY - area.top) / area.height) * FLAT.height];
    };

    // Follows the pointer from the press until it is released.
    function follow(event, move, done) {
      event.preventDefault();
      const end = () => {
        removeEventListener("pointermove", move);
        removeEventListener("pointerup", end);
        removeEventListener("pointercancel", end);
        if (done) done();
      };
      addEventListener("pointermove", move);
      addEventListener("pointerup", end);
      addEventListener("pointercancel", end);
    }

    const pressable = (element, label, act) => {
      if (!change) return element;
      element.setAttribute("tabindex", "0");
      element.setAttribute("role", "button");
      element.setAttribute("aria-label", label);
      element.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          act();
        }
      });
      return element;
    };

    function draw() {
      const parts = marks.map(({ x, y, good }) => svg("circle", { cx: x, cy: y, r: 0.04 + 0.1 * good, class: "mark" }));
      parts.push(...labels.map(([, , text]) => text));
      for (const o of flat.openings) {
        const [x, y, width, height] = o.area, wide = width > height;
        const shape = svg("g", { class: `opening${o.open ? " open" : ""}` },
          svg("rect", { x: wide ? x : x + width / 2 - 0.25, y: wide ? y + height / 2 - 0.25 : y, width: wide ? width : 0.5,
            height: wide ? 0.5 : height, class: "hit" }));
        if (o.open) {  // the leaf, turned into the room
          const length = Math.min(wide ? width : height, 0.9), inner = o.kind === "window" && (y > 5 || x < 1) ? (y > 5 && wide ? -1 : 1) : 1;
          shape.append(svg("line", wide ? { x1: x, y1: y + height / 2, x2: x + 0.25 * length, y2: y + height / 2 + inner * 0.95 * length }
            : { x1: x + width / 2, y1: y, x2: x + width / 2 + 0.95 * length, y2: y + 0.25 * length }));
        } else {
          shape.append(svg("rect", { x, y, width, height, class: o.kind }));
        }
        const act = () => {
          o.open = !o.open;
          draw();
          change("plan");
        };
        shape.addEventListener("click", () => { if (tool === "move") act(); });
        parts.push(pressable(shape, `${o.name}: ${o.open ? "otvoreno" : "zatvoreno"}`, act));
      }
      flat.heaters.forEach((r, i) => {
        const shape = svg("g", { class: `heater${i === chosen ? " chosen" : ""}` },
          svg("rect", { x: r.x - 0.12, y: r.y - 0.12, width: r.width + 0.24, height: r.height + 0.24, class: "hit" }),
          svg("rect", { x: r.x, y: r.y, width: r.width, height: r.height, rx: 0.03 }));
        shape.addEventListener("pointerdown", (event) => {
          if (tool !== "move") return;
          const [px, py] = place(event), from = { x: r.x, y: r.y };
          chosen = i;
          marks = [];
          follow(event, (e) => {
            const [x, y] = place(e), next = { ...r, x: from.x + x - px, y: from.y + y - py };
            if (!free(next)) return;
            Object.assign(r, { x: next.x, y: next.y });
            draw();
          }, () => change("chosen"));
          draw();
          change("chosen");
        });
        shape.addEventListener("keydown", (event) => {
          const way = { ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, -0.1], ArrowDown: [0, 0.1] }[event.key];
          if (!way) return;
          event.preventDefault();
          const next = { ...r, x: r.x + way[0], y: r.y + way[1] };
          if (free(next)) Object.assign(r, { x: next.x, y: next.y });
          draw();
          drawing.querySelectorAll(".heater")[i].focus();
        });
        parts.push(pressable(shape, `${r.name}, ${r.watts} W. Strelice je pomjeraju.`, () => {
          chosen = i;
          draw();
          change("chosen");
        }));
      });
      drawing.replaceChildren(...parts);
    }

    const free = (r) => {
      const [x0, y0, x1, y1] = [r.x, r.y, r.x + r.width, r.y + r.height].map((v) => Math.round(v / FLAT.cell));
      if (x0 < 1 || y0 < 1 || x1 >= NX || y1 >= NY) return false;
      for (let row = y0; row < y1; ++row) for (let i = row * NX + x0; i < row * NX + x1; ++i) if (cells[i] !== 97) return false;
      return true;
    };

    let tool = "move";
    drawing.addEventListener("pointerdown", (event) => {
      if (tool === "move") return;
      let last = place(event);
      const stroke = (e) => {
        const next = place(e), length = Math.hypot(next[0] - last[0], next[1] - last[1]);
        for (let s = 0; s <= length; s += FLAT.cell) {
          const part = length ? s / length : 0, x = last[0] + part * (next[0] - last[0]), y = last[1] + part * (next[1] - last[1]);
          const [x0, y0] = [x - BRUSH / 2, y - BRUSH / 2].map((v) => Math.round(v / FLAT.cell)), width = Math.round(BRUSH / FLAT.cell);
          for (let row = Math.max(0, y0); row < Math.min(NY, y0 + width); ++row) {
            for (let column = Math.max(0, x0); column < Math.min(NX, x0 + width); ++column) flat.drawn.set(row * NX + column, tool === "build" ? 105 : 97);
          }
        }
        last = next;
        change("plan");
      };
      follow(event, stroke);
      stroke(event);
    });
    drawing.addEventListener("pointermove", (event) => {
      if (!field || event.buttons) return tip.hide();
      const [x, y] = place(event), i = Math.floor(y / FLAT.cell) * NX + Math.floor(x / FLAT.cell);
      if (!(i >= 0 && i < field.length) || cells[i] === 46) return tip.hide();
      return tip.show(event, "", [{ value: celsius(field[i] / 100), label: { 119: "vanjski zid", 105: "unutrašnji zid", 100: "vrata", 103: "prozor" }[cells[i]] || "" }]);
    });
    drawing.addEventListener("pointerleave", tip.hide);
    draw();
    return {
      element: box, draw, free,
      show(next) { field = next; paint(); },
      plan() { cells = letters(flat); return cells; },
      target() { table = paintTable(flat.target); paint(); },
      tool(value) { tool = value; box.classList.toggle("drawing", tool !== "move"); },
      marks(value) { marks = value; draw(); },
      get chosen() { return chosen; },
    };
  }

  const scaleBar = (flat) => {
    const bar = h("div", { class: "heat-scale" });
    const fill = () => {
      const [low, high] = [flat.target - 14, flat.target + 8], table = paintTable(flat.target);
      const stops = Array.from({ length: 23 }, (_, k) => {
        const i = 3 * Math.round((low + k + 60) * 10);
        return `rgb(${table[i]}, ${table[i + 1]}, ${table[i + 2]})`;
      });
      bar.replaceChildren(h("i", { style: { background: `linear-gradient(90deg, ${stops.join(", ")})` } }),
        h("div", null, [low, flat.target, high].map((t, k) => h("span", { style: { left: `${[0, 100 * 14 / 22, 100][k]}%` } },
          celsius(t, 0)))));
    };
    fill();
    return { element: bar, fill };
  };

  // The numbers next to the picture: the flat, and what each phase of the solver took.
  function readings() {
    const numbers = h("div", { class: "heat-numbers" }), phases = h("div", { class: "heat-phases" }), title = h("h3");
    return {
      elements: [h("div", { class: "card" }, numbers), h("div", { class: "card" }, title, phases)],
      numbers(seconds, { mean, comfortable, watts }) {
        const clock = `${Math.floor(seconds / 3600)} h ${String(Math.floor(seconds / 60) % 60).padStart(2, "0")} min`;
        numbers.replaceChildren(...[["Prošlo je", clock], ["Prosjek u stanu", celsius(mean)],
          ["Ugodno (±1,5 °C)", format.percent(comfortable)], ["Grijanje troši", `${format.number(watts)} W`]]
          .map(([name, value]) => h("div", null, h("span", { class: "note small" }, name), h("b", null, value))));
      },
      title(unknowns, threads) {
        title.textContent = `Jedan sistem, ${format.number(unknowns)} nepoznatih, ${format.threads(threads)}`;
      },
      phases(counts) {
        phases.replaceChildren(...[["Analiza", "analyze", "jednom, jer mreža ostaje ista"],
          ["Faktorizacija", "factor", "kad se promijeni zid, prozor ili vrata"],
          ["Rješavanje", "solve", `za svakih ${STEP} sekundi u stanu`]].map(([name, key, why]) => h("div", null, h("b", null, name),
          h("span", { class: "time" }, format.time(counts[key][1])), h("span", { class: "time" }, `${format.number(counts[key][0])}×`),
          h("small", null, why))));
      },
    };
  }

  // ---------- live ----------

  function live(root, flat) {
    let running = true, changed = true, seconds = 0, busy = false;
    const counts = { analyze: [0, 0], factor: [0, 0], solve: [0, 0] };
    const said = h("p", { class: "note small", role: "status" });
    const view = picture(flat, (what) => {
      if (what === "plan") changed = true;
      else search.textContent = `Nađi najbolje mjesto: ${flat.heaters[view.chosen].name.toLowerCase()}`;
    });
    const scale = scaleBar(flat);
    const side = readings();

    async function frame() {
      if (changed) {
        changed = false;
        const answer = await askPlan(flat, view.plan());
        if (answer.fresh || !counts.analyze[0]) counts.analyze = [counts.analyze[0] + 1, answer.analyze_s];
        counts.factor = [counts.factor[0] + 1, answer.factor_s];
        side.title(answer.unknowns, answer.threads);
      }
      const answer = await ask({ do: "step", steps: STEPS, outside: flat.outside, target: flat.target, heaters: flat.heaters.map(heaterOf) });
      seconds += STEPS * STEP;
      const [count, mean] = counts.solve;
      counts.solve = [count + STEPS, count ? 0.9 * mean + 0.1 * answer.solve_s : answer.solve_s];
      view.show(answer.field);
      side.numbers(seconds, answer);
      side.phases(counts);
    }

    async function restart() {
      seconds = 0;
      await ask({ do: "reset", celsius: FLAT.start });
    }

    async function loop() {
      try {
        while (root.isConnected) {
          const start = performance.now();
          if ((running || changed) && !busy) await frame();
          await new Promise((next) => setTimeout(next, Math.max(0, 33 - (performance.now() - start))));
          if (document.hidden) await new Promise((next) => document.addEventListener("visibilitychange", next, { once: true }));
        }
      } catch (error) {
        said.textContent = error.message;
        said.className = "problem";
      }
    }

    // Along every wall of every room, each 20 cm: one solve for each place, all with the same factor.
    function wallPlaces(own) {
      const [long, deep] = [Math.max(own.width, own.height), Math.min(own.width, own.height)], gap = 0.075, places = [];
      const add = (x, y, width, height) => {
        const place = { x, y, width, height, watts: own.watts };
        if (view.free(place)) places.push(place);
      };
      for (const { area: [x, y, width, height] } of FLAT.rooms) {
        for (let s = gap; s + long <= width - gap; s += 0.2) {
          add(x + s, y + gap, long, deep);
          add(x + s, y + height - gap - deep, long, deep);
        }
        for (let s = gap; s + long <= height - gap; s += 0.2) {
          add(x + gap, y + s, deep, long);
          add(x + width - gap - deep, y + s, deep, long);
        }
      }
      return places;
    }

    async function findPlace() {
      if (busy) return;
      busy = true;
      search.disabled = true;
      try {
        const own = flat.heaters[view.chosen], others = flat.heaters.filter((r) => r !== own).map(heaterOf);
        const places = [heaterOf(own), ...wallPlaces(own)], scores = [];
        let time = 0;
        while (scores.length < places.length) {
          const part = places.slice(scores.length, scores.length + 12);
          const answer = await ask({ do: "try", outside: flat.outside, target: flat.target, heaters: others, places: part });
          scores.push(...answer.scores);
          time += answer.solve_s * part.length;
          const known = scores.map((s, i) => [s, places[i]]).filter(([s]) => s), spreads = known.map(([s]) => s.spread);
          const [best, worst] = [Math.min(...spreads), Math.max(...spreads)];
          view.marks(known.slice(1).map(([s, p]) => ({ x: p.x + p.width / 2, y: p.y + p.height / 2, good: ((worst - s.spread) / (worst - best || 1)) ** 2 })));
          said.textContent = `Probano ${scores.length} od ${places.length} mjesta…`;
          if (!root.isConnected) return;
        }
        const winner = scores.reduce((b, s, i) => (s && (!scores[b] || s.spread < scores[b].spread) ? i : b), 0);
        Object.assign(own, { x: places[winner].x, y: places[winner].y, width: places[winner].width, height: places[winner].height });
        view.marks([]);
        const text = (s) => `${format.percent(s.comfortable)} stana uz ${format.number(s.watts)} W`;
        said.textContent = (winner === 0 ? `Sadašnje mjesto je najbolje: kad se temperatura ustali, ugodno je ${text(scores[0])}. `
          : `Našlo se bolje mjesto. Kad se temperatura ustali, ugodno je ${text(scores[winner])}, a na starom mjestu ${text(scores[0])}. `)
          + `Probano je ${places.length} mjesta uz zidove. Svako je jedan sistem, a svi koriste istu faktorizaciju, pa je sve trajalo ${format.time(time)}.`;
      } catch (error) {
        said.textContent = error.message;
      } finally {
        busy = false;
        search.disabled = false;
      }
    }

    const button = h("button", { type: "button", class: "btn main", onclick: () => {
      running = !running;
      button.textContent = running ? "Pauza" : "Nastavi";
    } }, "Pauza");
    const slider = (name, key, low, high, then) => {
      const value = h("output", null, celsius(flat[key], 0));
      return h("label", null, h("span", null, name, value), h("input", { type: "range", min: low, max: high, step: 1, value: flat[key],
        oninput: (event) => {
          flat[key] = Number(event.target.value);
          value.textContent = celsius(flat[key], 0);
          view.marks([]);
          then?.();
        } }));
    };
    const tools = h("div"), walls = h("div");
    const setTool = (value) => {
      view.tool(value);
      tools.replaceChildren(choice([["move", "Pomjeraj i otvaraj"], ["build", "Zidaj"], ["tear", "Ruši"]], value, setTool, "Alat"));
    };
    const setWalls = (insulated) => {
      if (flat.insulated !== insulated) changed = true;
      flat.insulated = insulated;
      view.marks([]);
      walls.replaceChildren(choice([[false, "Bez izolacije"], [true, "Sa izolacijom"]], insulated, setWalls, "Vanjski zidovi"));
    };
    const search = h("button", { type: "button", class: "btn", onclick: findPlace });
    search.textContent = `Nađi najbolje mjesto: ${flat.heaters[0].name.toLowerCase()}`;
    setTool("move");
    setWalls(flat.insulated);
    root.append(h("div", { class: "heat" },
      h("div", null, h("div", { class: "filters" }, button,
        h("button", { type: "button", class: "btn", onclick: () => {
          Object.assign(flat, fresh());
          P08.open("grijanje");
        } }, "Ispočetka"), tools), view.element, h("div", { class: "below" }, scale.element, said)),
      h("div", { class: "side" },
        side.elements[0],
        h("div", { class: "card knobs" }, slider("Napolju", "outside", -20, 15), slider("Termostat", "target", 16, 25, () => {
          view.target();
          scale.fill();
        }), walls),
        side.elements[1],
        search)));
    restart().then(loop);
  }

  const parts = { picture, fresh, scaleBar, readings, NX, NY };
  P08.tabs.splice(1, 0, {
    id: "grijanje", title: "Grijanje", filters: [],
    async render(root) {
      root.append(h("h2", { style: { "margin-top": 0 } }, "Kako ugrijati stan"),
        h("p", { class: "note" }, "Napolju je zima, a stan je danima bio prazan. Svaka slika je rješenje rijetkog sistema jednačina, po jedna "
          + "nepoznata za svaki kvadratić od 2,5 cm, i računa ga naš solver."));
      const flat = fresh();
      if (!isSaved()) {
        try {
          await askPlan(flat, letters(flat));
        } catch (error) {
          if (!error.missing) throw error;
          return P08.heatRecording(root, parts);
        }
        root.append(h("p", { class: "note" }, "Pomjerite grijalice, otvorite prozor ili vrata, dozidajte zid."));
        return live(root, flat);
      }
      return P08.heatRecording(root, parts);
    },
  });
})();
