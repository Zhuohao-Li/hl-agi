"use strict";

const get = id => document.getElementById(id);
const panels = [...document.querySelectorAll("article")];
panels.forEach(panel => panel.append(get("panel").content.cloneNode(true)));
const tabs = [...document.querySelectorAll("[data-task]")];

let task, runs, maxStep, dt, step, playing, clock, animation;
const labels = {
  reacher: {
    question: "怎样让指尖更快靠近目标？",
    intro: "红圈是目标，虚线表示剩余距离。回报同时扣除距离和控制代价，分数越高越好。",
    strategies: ["沿目标方向施力", "规划关节角度并制动"],
    metric: "指尖到目标的距离（cm）",
    speed: 0.125,
  },
  pendulum: {
    question: "摆杆快要直立时，小车为什么还会失稳？",
    intro: "单看倾角，小车会逐渐滑向轨道边缘。加入位置和速度反馈后，观察小车能否保持居中。",
    strategies: ["只根据倾角推车", "增加位置与速度反馈"],
    metric: "小车相对中心的位置（cm）",
    speed: 4,
  },
};

function metric(frame) {
  const [, x, , tipX, tipY, targetX, targetY] = frame;
  return 100 * (task === "pendulum" ? x : Math.hypot(tipX - targetX, tipY - targetY));
}

function arm(frames, index) {
  const [, x, y, tipX, tipY, targetX, targetY] = frames[index];
  const tx = tipX * 500, ty = tipY * 500;
  const gx = targetX * 500, gy = targetY * 500;
  const trail = frames.slice(0, index + 1).map(f => [f[3] * 500, f[4] * 500]).join(" ");
  return `<g transform="translate(220 120) scale(1 -1)">
    <circle r="105" fill="none" stroke="#cfddd8" stroke-dasharray="3 5"/>
    <polyline points="${trail}" stroke="currentColor" opacity=".4" fill="none" stroke-width="2"/>
    <line x1="${tx}" y1="${ty}" x2="${gx}" y2="${gy}" stroke="#cf4848" stroke-dasharray="3 4"/>
    <path d="M0 0 L${x * 500} ${y * 500} L${tx} ${ty}" fill="none"
      stroke="currentColor" stroke-width="10" stroke-linejoin="round"/>
    <circle r="9" fill="#1b302f"/>
    <circle cx="${x * 500}" cy="${y * 500}" r="7" fill="white" stroke="currentColor" stroke-width="4"/>
    <circle cx="${tx}" cy="${ty}" r="6" fill="currentColor" stroke="white" stroke-width="2"/>
    <circle cx="${gx}" cy="${gy}" r="9" stroke="#cf4848" stroke-width="2" fill="none"/>
  </g>`;
}

function pendulum([, position, angle]) {
  const x = 220 + 170 * position;
  return `<path d="M50 181 H390 M50 170 V191 M390 170 V191" fill="none"
    stroke="#90a7a1" stroke-width="4"/>
    <path d="M220 41 V195" stroke="#90a7a1" stroke-dasharray="4 4"/>
    <g font-size="12" text-anchor="middle" fill="#526564">
      <text x="50" y="213">−1 m</text><text x="220" y="213">0</text><text x="390" y="213">+1 m</text>
    </g>
    <g transform="translate(${x} 166)">
      <rect x="-22" y="-8" width="44" height="21" rx="5" fill="#1b302f"/>
      <g transform="rotate(${angle * 180 / Math.PI})" fill="currentColor">
        <rect x="-5" y="-102" width="10" height="102" rx="5"/>
        <circle cy="-102" r="9"/>
      </g>
      <circle r="5" fill="white"/>
    </g>`;
}

// Both paths share one time base and one vertical scale. Stop at termination.
function plot() {
  const series = runs.map(run => run.frames.map(metric));
  const all = series.flat();
  const lo = Math.min(0, Math.floor(Math.min(...all) / 5) * 5);
  const hi = Math.ceil(Math.max(...all) / 5) * 5;
  get("high").textContent = hi;
  get("low").textContent = lo;
  const y = value => 76 - 63 * (value - lo) / (hi - lo);
  const paths = series.map((values, i) => {
    const points = values.map((value, t) => [t * 900 / maxStep, y(value)]).join(" ");
    return `<polyline points="${points}" stroke="var(--${i ? 'primary' : 'secondary'})"
      fill="none" stroke-width="2" vector-effect="non-scaling-stroke"/>`;
  });
  const chart = get("plot");
  chart.setAttribute("aria-label", labels[task].metric + "，横轴为仿真步数");
  chart.setAttribute("preserveAspectRatio", "none");
  chart.innerHTML = `<path d="M0 13H900 M0 ${y(0)}H900 M0 76H900" stroke="#dce5e2"/>
    ${paths.join("")}<line id="cursor" y1="2" y2="88" stroke="#1b302f" stroke-width="2"/>`;
}

function format(value) {
  return value.toFixed(task === "pendulum" ? 0 : 2);
}

function show(t) {
  step = t;
  get("slider").value = t;
  get("time").textContent = (t * dt).toFixed(2) + " s";
  get("step").textContent = `第 ${t} / ${maxStep} 步`;
  get("cursor").setAttribute("transform", `translate(${t * 900 / maxStep} 0)`);
  panels.forEach((panel, i) => {
    const { frames, terminated } = runs[i];
    const index = Math.min(t, frames.length - 1);
    const frame = frames[index];
    panel.querySelector("svg").innerHTML = task === "reacher" ? arm(frames, index) : pendulum(frame);
    const [state, score] = panel.querySelectorAll(".readings span");
    const noun = task === "reacher" ? "距离" : "位置";
    state.textContent = `${noun} ${metric(frame).toFixed(2)} cm`;
    const status = index < frames.length - 1 ? "累计" : (terminated ? "失稳" : "到时");
    score.textContent = `${status} · ${format(frame[0])} 分`;
  });
}

function play(active) {
  cancelAnimationFrame(animation);
  playing = active;
  clock = performance.now();
  get("play").textContent = active ? "暂停" : step === maxStep ? "重播" : "播放";
  if (active) animation = requestAnimationFrame(tick);
}

function setup(name) {
  task = name;
  const data = TRACES[task];
  const config = labels[task];
  runs = data.seeds[get("seed").value];
  dt = data.dt;
  maxStep = Math.max(...runs.map(run => run.frames.length - 1));
  tabs.forEach(tab => tab.setAttribute("aria-pressed", tab.dataset.task === task));
  get("question").textContent = config.question;
  get("intro").textContent = config.intro;
  get("measure").textContent = config.metric;
  get("speed").value = config.speed;
  get("slider").max = maxStep;
  get("source").textContent = `${data.id}  ·  每步 ${dt * 1000} ms`;
  panels.forEach((panel, i) => {
    panel.querySelector("h2").textContent = (i ? "改进" : "基线") + " · " + runs[i].name;
    panel.querySelector("small").textContent = config.strategies[i];
    panel.querySelector("strong").textContent = format(runs[i].frames.at(-1)[0]);
  });
  plot();
  show(0);
  play(!matchMedia("(prefers-reduced-motion: reduce)").matches);
}

function tick(now) {
  const interval = dt * 1000 / Number(get("speed").value);
  const advance = Math.floor((now - clock) / interval);
  if (advance > 0) {
    clock += advance * interval;
    show(Math.min(step + advance, maxStep));
    if (step === maxStep) return play(false);
  }
  animation = requestAnimationFrame(tick);
}

tabs.forEach(tab => tab.addEventListener("click", () => setup(tab.dataset.task)));
get("seed").addEventListener("change", () => setup(task));
get("play").addEventListener("click", () => {
  if (step === maxStep) show(0);
  play(!playing);
});
get("slider").addEventListener("input", event => {
  show(event.target.valueAsNumber);
  play(false);
});
document.addEventListener("visibilitychange", () => { if (document.hidden) play(false); });
setup("reacher");
