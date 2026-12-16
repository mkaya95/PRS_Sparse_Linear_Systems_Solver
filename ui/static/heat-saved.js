"use strict";
// Grijanje without the server: plays the recording that scripts/record_heat.py made with our solver.

async function heatPictures() {
  const packed = Uint8Array.from(atob(HEAT_DATA.field), (c) => c.charCodeAt(0));
  const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"));
  const bytes = new Uint8Array(await new Response(stream).arrayBuffer()), count = bytes.length / 2, size = count / HEAT_DATA.pictures;
  const all = new Int16Array(count);
  // Low bytes, then high bytes. Each picture is stored as the change from the one before.
  for (let i = 0; i < count; ++i) all[i] = (bytes[i] | (bytes[count + i] << 8)) + (i < size ? 0 : all[i - size]);
  return Array.from({ length: HEAT_DATA.pictures }, (_, k) => all.subarray(k * size, (k + 1) * size));
}

// The temperatures are saved in steps. Where the flat is evenly warm, one step covers many cells, and the lines of equal
// temperature would follow its edge. So neighbours that are one step apart even out. Larger differences are real.
function withoutSteps(saved, width, height) {
  let from = Float32Array.from(saved), to = new Float32Array(from.length);
  for (let pass = 0; pass < 10; ++pass) {
    for (let y = 0; y < height; ++y) {
      for (let x = 0; x < width; ++x) {
        const i = y * width + x, here = from[i];
        let sum = 0;
        const even = (j) => { if (Math.abs(from[j] - here) < 1.5) sum += from[j] - here; };
        if (x > 0) even(i - 1);
        if (x + 1 < width) even(i + 1);
        if (y > 0) even(i - width);
        if (y + 1 < height) even(i + width);
        to[i] = here + sum / 5;
      }
    }
    [from, to] = [to, from];
  }
  return from;
}

// Every cell of the plan from the four kept ones around it, in hundredths of a degree.
function heatField(picture, nx, ny) {
  const { every, degree } = HEAT_DATA, width = Math.floor(nx / every), height = Math.floor(ny / every);
  const saved = withoutSteps(picture, width, height);
  const field = new Int16Array(nx * ny), columns = [];
  const around = (cell, count) => {
    const at = Math.max(0, Math.min(count - 1, (cell - (every >> 1)) / every)), first = Math.min(count - 2, Math.floor(at));
    return [first, at - first];
  };
  for (let x = 0; x < nx; ++x) columns.push(around(x, width));
  for (let y = 0; y < ny; ++y) {
    const [row, down] = around(y, height), top = row * width, bottom = top + width;
    for (let x = 0; x < nx; ++x) {
      const [column, right] = columns[x];
      const above = saved[top + column] * (1 - right) + saved[top + column + 1] * right;
      const below = saved[bottom + column] * (1 - right) + saved[bottom + column + 1] * right;
      field[y * nx + x] = 100 * degree * (above * (1 - down) + below * down);
    }
  }
  return field;
}

// parts: what the live page is made of (heat.js)
P08.heatRecording = async (root, { picture, fresh, scaleBar, readings, NX, NY }) => {
  const saved = HEAT_DATA, pictures = await heatPictures(), flat = fresh();
  const view = picture(flat, null), side = readings(), said = h("p", { role: "status" });
  let event = null, last = -1;
  const show = (position) => {
    const k = Math.round(position * (saved.pictures - 1));
    if (k === last) return;
    last = k;
    const now = saved.events.filter((e) => e.picture <= k).pop();
    if (now !== event) {
      event = now;
      flat.openings.forEach((o) => { o.open = now.open.includes(o.id); });
      view.plan();
      view.draw();
      said.textContent = now.said;
    }
    const [mean, comfortable, watts] = saved.numbers[k];
    view.show(heatField(pictures[k], NX, NY));
    side.numbers((k + 1) * saved.minutes * 60, { mean, comfortable, watts });
  };
  const play = player(24, show, (position) => `${format.number((1 + Math.round(position * (saved.pictures - 1))) * saved.minutes / 60, 1)} h`);
  side.phases({ analyze: [1, saved.analyze_s], factor: [saved.factorizations, saved.factor_s], solve: [saved.steps, saved.solve_s] });
  side.title(saved.unknowns, saved.threads);
  root.append(h("p", { class: "note" }, "Ovo je snimak. Uživo se grijalice mogu pomjerati, prozori otvarati, a zidovi dozidati. Pokreće se sa ",
    h("code", null, "./run.sh grijanje"), ", na Linuxu ili WSL2."),
  h("div", { class: "heat" },
    h("div", null, play.element, view.element, h("div", { class: "below" }, scaleBar(flat).element, said)),
    h("div", { class: "side" }, side.elements)));
  show(1);
};
