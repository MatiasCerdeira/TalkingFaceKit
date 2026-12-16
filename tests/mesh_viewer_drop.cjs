// Run the exported page's drop handler with synthetic directory entries and HTTP responses.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

class Element {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.listeners = new Map();
    this.classList = new Set();
    this.classList.remove = name => this.classList.delete(name);
  }
  addEventListener(name, handler) { this.listeners.set(name, handler); }
  append(...children) { this.children.push(...children); }
  replaceChildren() { this.children = []; }
  setAttribute() {}
  removeAttribute() {}
  focus() {}
}

function file_entry(path) {
  const name = path.split("/").at(-1);
  return {name, fullPath:path, file:resolve => resolve({name})};
}

function folder_entry(...batches) {
  return {isDirectory:true, createReader() {
    let index = 0;
    return {readEntries:resolve => resolve(batches[index++] || [])};
  }};
}

const defaults = {minimum_duration_seconds:1.5, preset_minimum_seconds:2, preset_maximum_pause_seconds:1.25,
  minimum_raw_score:0.4, maximum_bridge_gap_seconds:0, maximum_face_gap_seconds:0.2,
  maximum_absolute_yaw_degrees:60, minimum_face_size_pixels:64, visual_filter:true, gnm_available:true};
const ids = ["drop", "video", "state", "results", "options", "viewer-defaults", "gnm-option", "gnm-help", "mesh_model",
  ...Object.keys(defaults)];
const nodes = new Map(ids.map(id => [id, new Element(id)]));
const duration = nodes.get("minimum_duration_seconds");
const pause = nodes.get("maximum_bridge_gap_seconds");
for (const [key, value] of Object.entries(defaults)) {
  if (typeof value !== "number") continue;
  const field = nodes.get(key);
  Object.defineProperty(field, "valueAsNumber", {get() { return Number(this.value); }});
  Object.assign(field, {validity:{valid:true, badInput:false}, labels:[{textContent:"Duración mínima"}]});
}
nodes.get("viewer-defaults").textContent = JSON.stringify(defaults);
nodes.get("mesh_model").value = "flame";
const uploads = [];
const minimums = [];
const pauses = [];
let in_flight = false;
const html = fs.readFileSync(process.argv[2], "utf8");
const descriptions = Array.from(
  html.matchAll(/<(?:input|select) id="([^"]+)"[^>]* aria-describedby="([^"]+)"/g),
);
assert.equal(descriptions.length, 8);
for (const [, control, tooltip] of descriptions) {
  assert.ok(html.includes(`<label for="${control}">`));
  assert.match(html, new RegExp(`<span id="${tooltip}" class="option-tip" role="tooltip">[^<]+</span>`));
}
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const context = {
  document:{getElementById:id => nodes.get(id), createElement:tag => new Element(tag),
    body:{dataset:{viewerServer:"4"}}},
  window:new Element("window"),
  fetch:async (url, request) => {
    assert.equal(url, "/analyze");
    assert.equal(in_flight, false);
    in_flight = true;
    const name = decodeURIComponent(request.headers["X-Video-Name"]);
    if (name === "offline.mp4") {
      in_flight = false;
      throw new TypeError("Failed to fetch");
    }
    assert.equal(request.body.name, name.split("/").at(-1));
    uploads.push(name);
    const options = JSON.parse(request.headers["X-Viewer-Options"]);
    minimums.push(options.minimum_duration_seconds);
    pauses.push(options.maximum_bridge_gap_seconds);
    assert.equal(options.minimum_raw_score, 0.4);
    assert.equal(options.minimum_face_coverage, undefined);
    assert.equal(options.maximum_face_gap_seconds, 0.2);
    assert.equal(options.maximum_absolute_yaw_degrees, options.visual_filter ? 60 : undefined);
    return {ok:!name.endsWith("bad.mov"), async json() {
      await Promise.resolve();
      in_flight = false;
      if (name.endsWith("bad.mov")) return {error:"Invalid video"};
      return {name, run:`run-${uploads.length}`, mesh_model:options.mesh_model, has_report:true,
        applied_min_raw_score:options.minimum_raw_score, applied_max_pause_seconds:options.maximum_bridge_gap_seconds ?? 1.25,
        applied_min_duration_seconds:
        name === "stale-settings.mp4" ? null : options.minimum_duration_seconds ?? 2, clips:[{
        sample_id:"sample", start_seconds:1, end_seconds:5, reason_codes:[]
      }], selected_count:1, discarded:[], failures:[]};
    }};
  },
};
vm.runInNewContext(script, context);

(async () => {
  const drop = nodes.get("drop").listeners.get("drop");
  const results = nodes.get("results"), state = nodes.get("state");
  const folder = folder_entry(
    [file_entry("/Videos/note.txt"), folder_entry([file_entry("/Videos/sub/bad.mov")])],
    [file_entry("/Videos/sub/other.MKV"), file_entry("/Videos/main.mp4")],
  );
  let readable = true;
  const processing = drop({dataTransfer:{items:[{
    kind:"file", webkitGetAsEntry() { assert.equal(readable, true); return folder; },
    getAsFile() { assert.equal(readable, true); return null; },
  }, {
    kind:"file", getAsFile() { assert.equal(readable, true); return {name:"also.webm"}; },
  }]}});
  readable = false;
  await processing;
  assert.deepEqual(uploads, ["also.webm", "Videos/main.mp4", "Videos/sub/bad.mov", "Videos/sub/other.MKV"]);
  assert.deepEqual(minimums, [1.5, 1.5, 1.5, 1.5]);
  assert.deepEqual(pauses, [0, 0, 0, 0]);
  assert.equal(state.textContent, "3 de 4 videos procesados · 3 clips exportados");
  assert.deepEqual(results.children.map(section => section.children[0].textContent), uploads);
  assert.match(results.children[2].children[1].textContent, /Invalid video/);
  assert.match(results.children[3].children[1].textContent, /Mín\. 1,5 s/);
  const actions = results.children[3].children[2].children[1];
  assert.equal(actions.children[0].href, "/run-4/dataset/samples/sample/mesh.html");
  assert.equal(actions.children[1].download, "other-clip-1.mp4");
  assert.equal(results.children[3].children.at(-1).children[0].href, "/run-4/report.html");
  assert.equal(results.hidden, false);

  duration.value = "";
  pause.value = "";
  await drop({dataTransfer:{items:[], files:[{name:"direct.mp4"}]}});
  assert.equal(uploads.at(-1), "direct.mp4");
  assert.equal(minimums.at(-1), undefined);
  assert.equal(pauses.at(-1), undefined);
  assert.equal(results.children.length, 1);
  duration.value = "0";
  await drop({dataTransfer:{items:[], files:[{name:"invalid-duration.mp4"}]}});
  assert.match(state.textContent, /Revisá.*Duración mínima/);
  assert.equal(uploads.length, 5);
  duration.value = "";
  await drop({dataTransfer:{items:[{
    kind:"file", webkitGetAsEntry:() => folder_entry([file_entry("/Empty/readme.txt")]), getAsFile:() => null,
  }]}});
  assert.equal(state.textContent, "No se encontraron videos compatibles.");
  assert.equal(uploads.length, 5);

  await drop({dataTransfer:{items:[], files:[{name:"offline.mp4"}]}});
  assert.match(results.children[0].children[1].textContent, /Sin conexión.*uv run python visualizador\.py/);

  duration.value = "1";
  await drop({dataTransfer:{items:[], files:[{name:"stale-settings.mp4"}]}});
  assert.match(results.children[0].children[1].textContent, /El servidor no confirmó la configuración/);
  assert.equal(results.children[0].children.length, 2);

  nodes.get("mesh_model").value = "gnm";
  pause.value = "0.8";
  nodes.get("visual_filter").value = "off";
  nodes.get("visual_filter").listeners.get("change")();
  await drop({dataTransfer:{items:[], files:[{name:"alternate-mesh.mp4"}]}});
  assert.equal(minimums.at(-1), 1);
  assert.equal(pauses.at(-1), 0.8);
  const card = results.children[0].children[2];
  assert.equal(card.children[1].children[0].href, `/run-${uploads.length}/dataset/samples/sample/gnm.html`);

  context.document.body.dataset.viewerServer = "__TFK_VIEWER_SERVER__";
  vm.runInNewContext(script, {...context});
  assert.equal(nodes.get("video").disabled, true);
  assert.equal(state.children[1].textContent, "uv run python visualizador.py");
})().catch(error => { console.error(error); process.exitCode = 1; });
