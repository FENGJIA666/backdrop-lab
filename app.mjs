import { sampleImage, predict, runExperiment, experimentSplit } from "./core.mjs";

const seed = 42;
const bench = document.querySelector("#bench");
const notes = document.querySelector("#notes");
const manual = document.querySelector("#manual");
const steps = [...document.querySelectorAll(".steps span")];
let stage = 0;
let baseline;
let repaired;
let shape = "circle";
let swapped = false;
let swapTried = false;
let count = 64;

const titleCase = word => word[0].toUpperCase() + word.slice(1);
const pct = value => Math.round(value * 100) + "%";
const score = group => group.correct + "/" + group.total + " · " + pct(group.accuracy);
const btn = (id, label) => '<button class="primary" id="' + id + '">' + label + ' <span class="arrow" aria-hidden="true">→</span></button>';
const heading = (name, description) => '<h2 id="stage-heading" tabindex="-1">' + name + '</h2><p class="description">' + description + '</p>';
const notebookSection = (name, body) => '<section><h3>' + name + '</h3>' + body + '</section>';

function draw(canvas, kind, bg, imageSeed) {
  const image = sampleImage(kind, bg, imageSeed);
  canvas.width = image.width;
  canvas.height = image.height;
  canvas.getContext("2d").putImageData(new ImageData(image.data, image.width, image.height), 0, 0);
  canvas.style.setProperty("--bg", "rgb(" + [...image.data.slice(0, 3)].join(",") + ")");
  canvas.setAttribute("aria-label", titleCase(kind) + " on " + bg);
  canvas.setAttribute("role", "img");
  return image;
}

function table(before, after) {
  const rows = [["Original colors", "aligned"], ["Swapped colors", "flipped"]];
  return '<table class="metrics"><thead><tr><th scope="col">Held-out set</th><th scope="col">Baseline</th>' +
    (after ? '<th scope="col">Retrained</th>' : "") + '</tr></thead><tbody>' +
    rows.map(([label, key]) => '<tr><th scope="row">' + label + '</th><td>' + score(before[key]) +
      '</td>' + (after ? '<td>' + score(after[key]) + '</td>' : '') + '</tr>').join('') + '</tbody></table>';
}

function buildView() {
  bench.innerHTML = heading("The training tray", "All 32 circles have blue backgrounds. All 32 triangles have amber backgrounds.") +
    '<figure class="tray"><div class="grid"></div><figcaption>First 8 of 64 training images · two labels, two backdrops</figcaption></figure>' +
    '<div class="actions">' + btn("train", "Train classifier") + '</div>';
  const grid = bench.querySelector(".grid");
  for (const scene of experimentSplit({ seed }).train.slice(0, 8)) {
    const tile = document.createElement("div");
    tile.className = "tile";
    const canvas = document.createElement("canvas");
    tile.append(canvas);
    grid.append(tile);
    draw(canvas, scene.shape, scene.background, scene.seed);
  }
}

function specimenView() {
  return '<div class="tray"><div class="inspect"><canvas id="specimen"></canvas><div class="inspect-controls">' +
    '<label for="shape">True shape &nbsp;</label><select id="shape"><option value="circle">Circle</option><option value="triangle">Triangle</option></select>' +
    '<button class="outline" id="swap">Swap background</button></div></div><p id="prediction" class="prediction" aria-live="polite"></p></div>';
}

function updateSpecimen() {
  const normal = shape === "circle" ? "blue" : "amber";
  const bg = swapped ? (normal === "blue" ? "amber" : "blue") : normal;
  const item = baseline.examples.aligned.find(example => example.shape === shape);
  const image = draw(document.querySelector("#specimen"), shape, bg, item.seed);
  const result = predict((repaired || baseline).model, image);
  const match = result.label === shape ? "correct" : "incorrect";
  document.querySelector("#shape").value = shape;
  document.querySelector("#prediction").textContent = titleCase(bg) + " backdrop → predicted " + result.label + " (" + match + ")";
}

function testView() {
  bench.innerHTML = heading("Change only the backdrop", "Keep the same shape and position. Will the classifier keep its answer?") +
    specimenView() + table(baseline) + '<div class="actions">' + btn("repair", "Repair training set") + '</div>';
  updateSpecimen();
}

function repairView() {
  const options = [0, 16, 32, 48, 64].map(n => '<option' + (count === n ? " selected" : "") + '>' + n + '</option>').join('');
  bench.innerHTML = heading("Break the color shortcut", "Add amber circles and blue triangles, then retest on the same held-out images.") +
    '<div class="tray"><label class="repair-select">Counterexamples <select id="count">' + options + '</select></label>' +
    '<p class="minor">Adds equal numbers of both shapes to the original 64 training images.</p>' +
    '<div class="actions">' + btn("retrain", "Retrain classifier") + '</div></div>' +
    table(baseline, repaired) +
    (repaired ? specimenView() : '') + '<div class="actions"><button id="reset" class="outline">Start over</button></div>';
  if (repaired) updateSpecimen();
}

function renderNotes() {
  const prompts = [
    ["Make a prediction", "If a circle moves to an amber backdrop, which label will the model give it?"],
    ["Read the evidence", "A good score on images with the familiar color pairing can hide a shortcut. Compare both rows, then swap a single specimen."],
    ["Explain the change", "Which training examples made background color a less reliable clue? Which two scores support your answer?"]
  ];
  const [name, prompt] = prompts[stage];
  const run = repaired || baseline;
  const setup = '<dl><div><dt>Training images</dt><dd>' + (run?.training.total ?? 64) + '</dd></div>' +
    '<div><dt>Labels</dt><dd>2</dd></div><div><dt>Seed</dt><dd>42</dd></div></dl>';
  let body = notebookSection(name, '<p>' + prompt + '</p>') + notebookSection("Experiment setup", setup);
  if (stage === 0) body += notebookSection("Model", "<p>Logistic regression learns from pixel measurements in your browser.</p>");
  if (stage === 1) body += notebookSection("Paired test", '<p>' + (swapTried ? "You changed the background while keeping the same silhouette." : "The two test sets use the same 64 outlines. Each appears once on each backdrop.") + '</p>');
  if (stage === 2 && repaired) {
    body += notebookSection("Swapped-color result", '<p class="note-result">' + score(baseline.flipped) + ' before<br>' +
      score(repaired.flipped) + ' after adding ' + repaired.counterexamples + ' examples</p>');
  }
  notes.innerHTML = '<div class="notebook"><h2>Lab notebook</h2>' + body + '</div>';
}

function render(moveFocus = false) {
  steps.forEach((step, i) => {
    step.classList.toggle("current", i === stage);
    if (i === stage) step.setAttribute("aria-current", "step");
    else step.removeAttribute("aria-current");
  });
  [buildView, testView, repairView][stage]();
  renderNotes();
  if (moveFocus) document.querySelector("#stage-heading").focus();
}

bench.addEventListener("click", event => {
  const action = event.target.closest("button")?.id;
  if (action === "train") {
    baseline = runExperiment({ seed, counterexamples: 0 });
    stage = 1;
    render(true);
  } else if (action === "swap") {
    swapped = !swapped;
    swapTried = true;
    updateSpecimen();
    renderNotes();
  } else if (action === "repair") {
    stage = 2;
    render(true);
  } else if (action === "retrain") {
    repaired = runExperiment({ seed, counterexamples: count });
    swapped = true;
    render();
    document.querySelector("#retrain").focus();
    document.querySelector("#announce").textContent = "Retrained on " + repaired.training.total + " images. Swapped colors " + score(repaired.flipped) + ".";
  } else if (action === "reset") {
    stage = 0;
    baseline = repaired = undefined;
    shape = "circle";
    swapped = swapTried = false;
    count = 64;
    document.querySelector("#announce").textContent = "";
    render(true);
  }
});

bench.addEventListener("change", event => {
  if (event.target.id === "shape") {
    shape = event.target.value;
    updateSpecimen();
  }
  if (event.target.id === "count") {
    count = Number(event.target.value);
    if (repaired) {
      repaired = undefined;
      render();
      document.querySelector("#count").focus();
      document.querySelector("#announce").textContent = "Counterexample count changed. Retrain to see the new result.";
    }
  }
});

document.querySelector("#guide").addEventListener("click", () => manual.showModal());
render();
