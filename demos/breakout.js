"use strict";

const { starts, policies } = window.BREAKOUT;
const labels = {
  chase: "Chase", landing: "Landing", precision: "Precision", edge: "Edge",
  narrow: "Narrow", planner: "Planner", reference: "EnvPool",
};
const element = (id) => document.getElementById(id);
const columns = element("openings");
const selector = element("select");
const target = 864;

function append(parent, tag, text, className = "") {
  const child = document.createElement(tag);
  child.textContent = text;
  child.className = className;
  parent.append(child);
  return child;
}

const wins = policies.planner.filter((run) => run.score === target).length;
element("wins").textContent = wins + " / " + starts.length;
append(element("names"), "span", "策略");
append(element("averages"), "span", "均分");
for (const [name, runs] of Object.entries(policies)) {
  const mean = runs.reduce((total, run) => total + run.score, 0) / runs.length;
  append(element("names"), "span", labels[name], name);
  append(element("averages"), "span", mean.toFixed(2), name);
}

function selectOpening(index) {
  const start = starts[index];
  selector.value = String(index);
  for (const [i, button] of Array.from(columns.children).entries()) {
    button.setAttribute("aria-pressed", String(i === index));
  }
  const button = columns.children[index];
  columns.scrollLeft = button.offsetLeft - columns.offsetLeft
    - (columns.clientWidth - button.clientWidth) / 2;

  element("opening").textContent = "等待 " + start.noops + " 帧 · 种子 " + start.seed;
  const detail = element("detail");
  detail.replaceChildren();
  for (const [name, runs] of Object.entries(policies)) {
    const run = runs[index];
    const row = append(detail, "tr", "", name);
    append(row, "th", labels[name]).scope = "row";
    const meter = append(append(row, "td", ""), "div", "", "meter");
    const track = append(meter, "span", "", "track");
    append(track, "i", "").style.setProperty("--fraction", 100 * run.score / target + "%");
    append(meter, "b", run.score);
    for (const value of [run.steps, run.frames]) {
      append(row, "td", value.toLocaleString("en-US"));
    }
  }
  const delta = policies.planner[index].score - policies.narrow[index].score;
  const diff = policies.planner[index].frames - policies.reference[index].frames;
  const comparison = delta ? "Planner 比 Narrow 多得 " + delta + " 分。" : "Planner 与 Narrow 同分。";
  const frames = diff === 0 ? "两者用时相同。" :
    "Planner 比 EnvPool " + (diff > 0 ? "多用 " : "少用 ") + Math.abs(diff).toLocaleString("en-US") + " 帧。";
  element("finding").textContent = comparison + "Planner 和 EnvPool 均得 864 分。" + frames;
}

starts.forEach(({ noops }, index) => {
  const column = append(columns, "button", "", "column");
  append(column, "span", noops);
  const scores = [];
  for (const [name, runs] of Object.entries(policies)) {
    const { score } = runs[index];
    const tile = append(column, "i", "");
    tile.style.setProperty("--fraction", score / target);
    tile.title = labels[name] + " · " + score + " 分";
    scores.push(tile.title);
  }
  column.setAttribute("aria-label", "等待 " + noops + " 帧，" + scores.join("，"));
  column.addEventListener("click", () => selectOpening(index));
  selector.add(new Option(noops + " 帧", index));
});
selector.addEventListener("change", () => selectOpening(Number(selector.value)));
selectOpening(1);
