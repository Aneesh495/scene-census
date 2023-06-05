const $ = (name) => document.getElementById(name);
const canvas = $("canvas");
const context = canvas.getContext("2d");
const state = { record: null, image: null, overlay: null, zoom: 1, pan: [0, 0], selected: null,
  drawing: null, vertices: [], categories: new Map(), records: [], offset: 0, batch: null };

const endpoint = (path = "") => `/api/reviews/${state.record.id}${path}`;
const tell = (message) => { $("status").textContent = message; };

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.message || response.statusText);
  return data;
}
function post(path, payload, headers = {}) {
  return api(path, { method: "POST", body: payload, headers: { "X-Scene-Request": "review-v1", ...headers } });
}
function option(value, label) {
  const element = document.createElement("option");
  element.value = value;
  element.textContent = label;
  return element;
}
function button(label, handler) {
  const element = document.createElement("button");
  element.textContent = label;
  element.addEventListener("click", handler);
  return element;
}
function scene() {
  return $("original").checked ? state.record.prediction : state.record.annotation;
}
function rgb(color) {
  return [1, 3, 5].map((offset) => parseInt(color.slice(offset, offset + 2), 16));
}
function transform(image) {
  const [w, h] = image.raw;
  return [[1, 0, 0, 1, 0, 0], [-1, 0, 0, 1, w, 0], [-1, 0, 0, -1, w, h],
    [1, 0, 0, -1, 0, h], [0, 1, 1, 0, 0, 0], [0, 1, -1, 0, h, 0],
    [0, -1, -1, 0, h, w], [0, -1, 1, 0, 0, w]][image.orientation - 1];
}
function makeOverlay() {
  const doc = scene();
  const [width, height] = doc.size;
  const ctx = document.createElement("canvas").getContext("2d");
  ctx.canvas.width = width;
  ctx.canvas.height = height;
  const pixels = ctx.createImageData(width, height);
  for (const item of doc.segments) {
    const category = state.categories.get(item.category);
    const [r, g, b] = rgb(category.color);
    const a = item.id === state.selected ? 160 : category.kind === "stuff" ? 62 : 108;
    for (const [start, length] of item.runs) {
      for (let offset = start * 4; offset < (start + length) * 4; offset += 4) {
        pixels.data[offset] = r;
        pixels.data[offset + 1] = g;
        pixels.data[offset + 2] = b;
        pixels.data[offset + 3] = a;
      }
    }
  }
  ctx.putImageData(pixels, 0, 0);
  state.overlay = ctx.canvas;
}
function layout() {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const scale = Math.min(width / state.image.width, height / state.image.height) * state.zoom * .96;
  return { scale, x: (width - state.image.width * scale) / 2 + state.pan[0],
    y: (height - state.image.height * scale) / 2 + state.pan[1], width, height };
}
function render() {
  if (!state.image || !state.record) return;
  const { width, height, scale, x, y } = layout();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  context.scale(dpr, dpr);
  context.translate(x, y);
  context.scale(scale, scale);
  context.drawImage(state.image, 0, 0);
  context.transform(...transform(scene().image));
  if ($("overlay").checked) context.drawImage(state.overlay, 0, 0);
  context.lineWidth = 1.5 / scale;
  for (const item of scene().segments) {
    const type = state.categories.get(item.category);
    if (type.kind === "stuff" || (!$("boxes").checked && item.id !== state.selected)) continue;
    const [left, top, right, bottom] = item.box;
    context.strokeStyle = item.id === state.selected ? "#fff" : type.color;
    context.strokeRect(left, top, right - left, bottom - top);
  }
  if (state.vertices.length) {
    context.beginPath();
    state.vertices.forEach(([px, py], index) => index ? context.lineTo(px + .5, py + .5) : context.moveTo(px + .5, py + .5));
    context.strokeStyle = "#fff";
    context.stroke();
  }
}
function sourcePoint(event) {
  const bounds = canvas.getBoundingClientRect();
  const { scale, x, y } = layout();
  const u = (event.clientX - bounds.left - x) / scale;
  const v = (event.clientY - bounds.top - y) / scale;
  const matrix = new DOMMatrix(transform(scene().image));
  const raw = new DOMPoint(u, v).matrixTransform(matrix.inverse());
  return [Math.floor(raw.x), Math.floor(raw.y)];
}
function hit([x, y], entry, width) {
  const [left, top, right, bottom] = entry.box;
  if (x < left || y < top || x >= right || y >= bottom) return false;
  const wanted = y * width + x;
  let start = 0;
  let end = entry.runs.length;
  while (start < end) {
    const middle = (start + end) >>> 1;
    const [offset, length] = entry.runs[middle];
    if (wanted < offset) end = middle;
    else if (wanted >= offset + length) start = middle + 1;
    else return true;
  }
  return false;
}
function select(ident) {
  state.selected = ident;
  const item = scene().segments.find((entry) => entry.id === ident);
  $("box-edit").value = item ? item.box.join(", ") : "";
  if (item) $("category").value = item.category;
  const detail = $("segment-detail");
  detail.hidden = !item || item.category !== 8 || item.edited;
  const prior = state.categories.get(item?.prior_leaf);
  const distance = item?.open_distance;
  detail.textContent = detail.hidden ? "" : [
    "Model abstained.",
    prior ? `Top supported class: ${prior.name}.` : "",
    typeof distance === "number" ? `Descriptor distance: ${distance.toFixed(3)}.` : "",
  ].filter(Boolean).join(" ");
  for (const name of ["relabel", "delete", "resize", "erase"]) $(name).disabled = !item;
  makeOverlay();
  listSegments();
  render();
}
function listSegments() {
  const filter = $("filter").value;
  const list = $("segments");
  const counts = $("counts");
  list.replaceChildren();
  counts.replaceChildren();
  const totals = new Map();
  for (const item of scene().segments) {
    const category = state.categories.get(item.category);
    if (category.kind !== "stuff") totals.set(category.name, (totals.get(category.name) || 0) + 1);
    const uncertain = category.kind === "unknown" || (category.kind === "thing" && item.score < .45);
    if (filter === "uncertain" && !uncertain || filter === "things" && category.kind === "stuff"
        || filter === "stuff" && category.kind !== "stuff") continue;
    const row = button(category.name, () => select(item.id));
    row.dataset.segment = item.id;
    row.setAttribute("aria-pressed", String(item.id === state.selected));
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.backgroundColor = category.color;
    const info = document.createElement("small");
    info.textContent = item.edited ? "edited" : category.kind === "stuff" ? `${item.area.toLocaleString()} px` :
      category.kind === "unknown" ? "Abstained" : `Score ${item.score.toFixed(2)}`;
    row.prepend(swatch);
    row.append(info);
    list.append(row);
  }
  for (const [name, total] of totals) {
    const node = document.createElement("span");
    node.textContent = `${total} ${name}`;
    counts.append(node);
  }
}
async function loadExplorer() {
  state.records = await api(`/api/reviews?offset=${state.offset}`);
  listExplorer();
}
function listExplorer() {
  const node = $("library");
  node.replaceChildren();
  for (const item of state.records) {
    if ($("unknown-only").checked && !item.unknown ||
        !item.name.toLowerCase().includes($("search").value.toLowerCase())) continue;
    const row = button(item.name, () => attempt(async () => show(await api(`/api/reviews/${item.id}`))));
    row.setAttribute("aria-current", String(state.record?.id === item.id));
    const meta = document.createElement("small");
    meta.textContent = item.objects;
    row.append(meta);
    node.append(row);
  }
  $("prev").disabled = state.offset === 0;
  $("next").disabled = state.records.length < 80;
}
async function show(record) {
  const image = new Image();
  image.src = `/api/reviews/${record.id}/image`;
  await image.decode();
  state.record = record;
  state.image = image;
  state.zoom = 1;
  state.pan = [0, 0];
  state.drawing = null;
  state.vertices = [];
  $("original").checked = false;
  $("drawing-actions").hidden = true;
  $("empty").hidden = true;
  canvas.hidden = false;
  $("results").hidden = true;
  $("image-name").textContent = record.name;
  $("image-meta").textContent = `${record.prediction.size.join(" × ")} original pixels · ${record.prediction.image.format}`;
  sync();
  select(null);
  listExplorer();
}
function sync() {
  $("revision").textContent = `Rev ${state.record.revision}`;
  $("edit-panel").hidden = $("original").checked;
  $("export").disabled = false;
  $("evidence").disabled = false;
  $("metrics").disabled = !state.record.has_truth;
}
const settings = () => ({ tile: $("tile").checked ? "1" : "0", domain: $("domain").value });
async function upload(file, options = settings()) {
  return post("/api/reviews", file, { "X-Scene-Name": encodeURIComponent(file.webkitRelativePath || file.name),
    "X-Scene-Tile": options.tile, "X-Scene-Domain": options.domain });
}
async function attempt(action) {
  try { await action(); }
  catch (error) { tell(error.message); }
}
async function edit(action, details = {}) {
  if (!state.record || $("original").checked) return;
  const updated = await post(endpoint("/edit"), JSON.stringify({ revision: state.record.revision,
    id: state.selected, action, category: Number($("category").value), ...details }));
  state.record = updated;
  sync();
  select(updated.annotation.segments.some((entry) => entry.id === state.selected) ? state.selected : null);
  tell(`Saved revision ${updated.revision}`);
  await loadExplorer();
}
function polygon(mode) {
  state.drawing = mode;
  state.vertices = [];
  $("drawing-actions").hidden = !mode;
  if (mode) tell("Click at least three points on the image, then apply the polygon");
  render();
}
function download(doc, filename) {
  const blob = new Blob([JSON.stringify(doc)], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

$("file").addEventListener("change", () => attempt(async () => {
  const [file] = $("file").files;
  if (!file) return;
  tell("Running inference");
  await show(await upload(file));
  await loadExplorer();
  tell("Prediction ready");
}));
$("folder").addEventListener("change", () => {
  const files = [...$("folder").files].filter((entry) => /\.(jpg|jpeg|png|webp)$/i.test(entry.name));
  if (!files.length || files.length > 2000) return tell("Select a folder with 1 to 2,000 supported images");
  if (state.batch?.working) return tell("Pause the current folder before selecting another");
  state.batch = { files, index: 0, failed: 0, paused: false, working: false, settings: settings() };
  $("batch-status").hidden = false;
  $("pause").disabled = false;
  attempt(batch);
});
async function batch() {
  const job = state.batch;
  if (job.working) return;
  job.working = true;
  $("pause").textContent = "Pause";
  try {
    for (; job.index < job.files.length && !job.paused; job.index++) {
      $("batch-label").textContent = `${job.index} / ${job.files.length}`;
      try {
        const record = await upload(job.files[job.index], job.settings);
        if (!state.record) await show(record);
      } catch (error) {
        job.failed++;
        tell(error.message);
      }
    }
  } finally {
    job.working = false;
    $("batch-label").textContent = `${job.index} / ${job.files.length} · ${job.failed} failed`;
    $("pause").textContent = job.paused ? "Resume" : "Pause";
    $("pause").disabled = job.index === job.files.length;
    await loadExplorer();
  }
}
$("pause").addEventListener("click", () => {
  if (state.batch.working) {
    state.batch.paused = true;
    $("pause").textContent = "Pausing";
  } else {
    state.batch.paused = false;
    attempt(batch);
  }
});
$("refresh").addEventListener("click", () => attempt(loadExplorer));
$("prev").addEventListener("click", () => { state.offset -= 80; attempt(loadExplorer); });
$("next").addEventListener("click", () => { state.offset += 80; attempt(loadExplorer); });
$("search").addEventListener("input", listExplorer);
$("unknown-only").addEventListener("change", listExplorer);
$("filter").addEventListener("change", () => { if (state.record) listSegments(); });
for (const name of ["overlay", "boxes"]) $(name).addEventListener("change", render);
$("original").addEventListener("change", () => { if (state.record) { polygon(null); sync(); select(null); } });
$("fit").addEventListener("click", () => { state.zoom = 1; state.pan = [0, 0]; render(); });
$("larger").addEventListener("click", () => { state.zoom = Math.min(10, state.zoom * 1.35); render(); });
$("smaller").addEventListener("click", () => { state.zoom = Math.max(.5, state.zoom / 1.35); render(); });
$("relabel").addEventListener("click", () => attempt(() => edit("relabel")));
$("delete").addEventListener("click", () => attempt(() => edit("delete")));
$("resize").addEventListener("click", () => attempt(() => edit("resize", {
  box: $("box-edit").value.split(",").map((value) => Number(value.trim())),
})));
$("paint").addEventListener("click", () => polygon("paint"));
$("erase").addEventListener("click", () => polygon("erase"));
$("cancel-poly").addEventListener("click", () => polygon(null));
$("apply-poly").addEventListener("click", () => attempt(async () => {
  await edit(state.drawing, { points: state.vertices });
  polygon(null);
}));
$("export").addEventListener("click", () => download(state.record.annotation, "annotation.json"));
$("evidence").addEventListener("click", () => download(state.record.prediction, "prediction.json"));
$("truth").addEventListener("change", () => attempt(async () => {
  if (!state.record) throw new Error("Open an image before attaching a reference");
  const [file] = $("truth").files;
  await post(endpoint("/truth"), file);
  state.record.has_truth = true;
  sync();
  tell("Reference attached");
}));
$("metrics").addEventListener("click", () => attempt(async () => {
  const result = await api(endpoint("/metrics"));
  const panel = $("results");
  const table = document.createElement("table");
  for (const [label, prediction, edited] of [
    ["Panoptic quality", result.prediction.pq, result.edited.pq],
    ...[...state.categories.values()].map((type) => [`${type.name} IoU`,
      result.prediction.class[type.id].iou, result.edited.class[type.id].iou]),
  ]) {
    const row = table.insertRow();
    const head = document.createElement("th");
    head.textContent = label;
    row.append(head);
    for (const value of [prediction, edited]) row.insertCell().textContent = value === null ? "n/a" : value.toFixed(3);
  }
  const title = document.createElement("p");
  title.textContent = "Prediction and edited metrics";
  panel.replaceChildren(title, table);
  panel.hidden = false;
}));
let drag = null;
canvas.addEventListener("pointerdown", (event) => {
  if (event.button === 1 || event.shiftKey) {
    drag = [event.clientX, event.clientY, ...state.pan];
    canvas.setPointerCapture(event.pointerId);
    event.preventDefault();
  }
});
canvas.addEventListener("pointermove", (event) => {
  if (!state.image) return;
  if (drag) {
    state.pan = [drag[2] + event.clientX - drag[0], drag[3] + event.clientY - drag[1]];
    render();
  }
  $("cursor").textContent = sourcePoint(event).join(", ");
});
canvas.addEventListener("pointerup", (event) => {
  if (drag) { drag = null; return; }
  if (!state.record || event.button !== 0) return;
  const point = sourcePoint(event);
  const [width, height] = scene().size;
  if (point[0] < 0 || point[0] >= width || point[1] < 0 || point[1] >= height) return;
  if (state.drawing) {
    if (state.vertices.length < 2048) state.vertices.push(point);
    render();
  } else {
    select(scene().segments.find((entry) => hit(point, entry, width))?.id ?? null);
  }
});
canvas.addEventListener("pointercancel", () => { drag = null; });
new ResizeObserver(render).observe($("viewport"));
attempt(async () => {
  const taxonomy = await api("/api/taxonomy");
  taxonomy.categories.forEach((entry) => {
    state.categories.set(entry.id, entry);
    $("category").append(option(entry.id, entry.name));
  });
  taxonomy.domains.forEach((domain) => $("domain").append(option(domain, domain)));
  $("model").textContent = `Model ${taxonomy.model_sha256.slice(0, 10)}`;
  await loadExplorer();
  if (state.records.length) await show(await api(`/api/reviews/${state.records[0].id}`));
});
