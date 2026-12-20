"use strict";

const byId = (id) => document.getElementById(id);
let view;
let worlds = [];
let busy = false;

function node(tag, text, kind) {
  const element = document.createElement(tag);
  element.textContent = text;
  if (kind) element.className = kind;
  return element;
}

async function api(path, data) {
  const response = await fetch(path, data === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({revision: view.revision, ...data})
  });
  const body = await response.json();
  if (!response.ok) {
    const error = new Error(body.error || "请求失败");
    error.status = response.status;
    throw error;
  }
  return body;
}

function chosen() {
  return worlds.find((world) => world.id === byId("world").value);
}

function updatePlayers(player) {
  const world = chosen();
  if (!world) return;
  byId("player").replaceChildren(...Object.entries(world.players).map(([id, profile]) => new Option(profile.name, id)));
  if (player) byId("player").value = player;
  updateProfile();
}

function updateProfile() {
  const profile = chosen()?.players[byId("player").value];
  byId("player-profile").textContent = profile ? `${profile.background} · ${profile.personality}` : "";
}

function refreshControls() {
  const available = Boolean(view?.story);
  byId("start").disabled = busy || !worlds.length;
  for (const id of ["save", "send", "action-text"]) byId(id).disabled = busy || !available;
  for (const id of ["world", "player", "method", "slot"]) byId(id).disabled = busy;
  byId("load").disabled = busy || !view?.slots.some(({slot}) => slot === Number(byId("slot").value));
  for (const button of document.querySelectorAll(".actions button")) button.disabled = busy;
  for (const button of byId("timeline-lines").querySelectorAll("button")) {
    button.disabled = busy || button.getAttribute("aria-current") === "true";
  }
  for (const id of ["fork-name", "fork-point", "fork"]) byId(id).disabled = busy || !view?.story?.timeline;
}

function renderSlots() {
  const select = byId("slot");
  for (const option of select.options) {
    const item = view.slots.find(({slot}) => slot === Number(option.value));
    const world = item && worlds.find(({id}) => id === item.world_id);
    option.textContent = item ? `存档 ${option.value} · ${world?.name} · 第 ${item.turn} 轮` : `存档 ${option.value} · 空`;
  }
}

function renderTimelines(timeline) {
  byId("timeline-panel").hidden = !timeline;
  if (!timeline) return;
  const names = new Map(timeline.lines.map(({id, label}) => [id, label]));
  const lines = timeline.lines.map((line) => {
    const item = node("li", "");
    const active = line.id === timeline.active;
    const button = node("button", active ? `${line.label} · 当前` : line.label, "timeline-button");
    button.type = "button";
    button.setAttribute("aria-current", String(active));
    const detail = `第 ${line.turn} 轮 · ${line.stage} · 主线${line.main_task === "complete" ? "已完成" : "进行中"}`;
    button.append(node("small", detail));
    if (line.parent) button.append(node("small", `源自 ${names.get(line.parent)} · 第 ${line.fork_turn} 轮`));
    button.addEventListener("click", () => run(async () => {
      view = await api("/api/timelines/switch", {timeline: line.id});
      byId("action-text").value = "";
      render();
      return `已切换到「${line.label}」。`;
    }, "正在切换时间线…"));
    item.append(button);
    return item;
  });
  byId("timeline-lines").replaceChildren(...lines);
  byId("fork-point").replaceChildren(new Option(`当前进度 · 第 ${timeline.lines.find(line => line.id === timeline.active).turn} 轮`, "current"));
  if (timeline.checkpoint !== null) {
    byId("fork-point").prepend(new Option(`约定成立时 · 第 ${timeline.checkpoint} 轮`, "pact"));
    byId("fork-point").value = "pact";
  }
}

function render() {
  const story = view.story;
  const history = byId("history");
  renderSlots();
  renderTimelines(story?.timeline);
  byId("pact-panel").hidden = !story?.pact;
  byId("edition").hidden = !story?.pact?.scene;
  if (!story) {
    refreshControls();
    return;
  }
  const world = worlds.find(({id}) => id === story.world);
  const player = world.players[story.player];
  byId("story-title").parentElement.dataset.world = world.id;
  byId("chapter").textContent = `${world.genre} · 第 ${story.chapter} 章`;
  byId("story-title").textContent = world.name;
  byId("location").textContent = `${story.location} · ${player.name} · 第 ${story.turn} 轮`;
  byId("start").textContent = "开启新故事";
  history.replaceChildren(node("p", story.opening));
  for (const entry of story.history) {
    const block = node("article", "", "turn");
    block.id = `turn-${entry.turn}`;
    block.append(node("p", `第 ${entry.turn} 轮 · ${entry.request}`, "request"), node("p", entry.narrative));
    if (entry.dialogue) block.append(node("p", `${entry.speaker}「${entry.dialogue}」`, "dialogue"));
    const sources = entry.attitude_sources?.length ? entry.attitude_sources : [entry.relationship_evidence].filter(Boolean);
    for (const source of sources) {
      const primary = entry.attitude_sources?.length && entry.relationship_evidence?.id === source.id;
      const evidence = node("a", `${primary ? "本次追问" : "经历依据"} · 第 ${source.turn} 轮`, "evidence-link");
      evidence.title = source.content;
      evidence.href = `#turn-${source.turn}`;
      block.append(evidence);
    }
    if (entry.errors.length) block.append(node("p", entry.errors[0].join(" "), "quiet"));
    history.append(block);
  }
  history.scrollTop = story.history.length ? history.scrollHeight : 0;
  byId("edition-scene").textContent = story.pact?.scene ?? "";
  byId("edition-options").replaceChildren();
  byId("actions").replaceChildren();
  for (const {id, label} of story.actions) {
    const askWhy = id === "pact_consult" && story.pact?.impression;
    const button = node("button", askWhy ? "问艾琳为何这样看我" : label);
    button.type = "button";
    button.addEventListener("click", () => turn({action: id}));
    const group = id.startsWith("edition_") ? "edition-options" : "actions";
    byId(group).append(button);
  }
  const labels = {active: "进行中", locked: "尚未解锁", complete: "已完成"};
  byId("tasks").replaceChildren(...story.tasks.map(({name, state}, index) => {
    const item = node("li", name);
    item.append(node("small", `${index === 0 ? "主线" : "支线"} · ${labels[state]}`));
    return item;
  }));
  byId("items").replaceChildren(...(story.items.length ? story.items : ["暂无物品"]).map((name) => node("li", name)));
  const meter = document.createElement("progress");
  meter.max = 100;
  meter.value = story.relationship.trust;
  meter.setAttribute("aria-label", "信任度");
  byId("relationship").replaceChildren(node("span", `${story.relationship.name} · 信任 ${meter.value}%`), meter);
  if (story.pact) {
    byId("pact-stage").textContent = story.pact.attitude
      ? `${story.pact.stage} · 艾琳${story.pact.attitude}`
      : story.pact.stage;
    const impression = story.pact.impression;
    byId("impression").hidden = !impression;
    if (impression) byId("impression").textContent = `${impression.care} · ${impression.voice}`;
    byId("pact-events").replaceChildren(...story.pact.events.map(({turn, text}) => {
      const item = node("li", text);
      const source = node("a", `第 ${turn} 轮`, "evidence-link");
      source.href = `#turn-${turn}`;
      item.append(source);
      return item;
    }));
  }
  const last = story.history.at(-1);
  const diagnostic = byId("diagnostics");
  diagnostic.replaceChildren();
  if (last) {
    diagnostic.append(node("p", `${last.accepted ? "接受" : "保留原状态"} · 模型调用 ${last.attempts} 次 · ${Math.round(last.elapsed_ms)} ms`));
    if (last.input_tokens !== null) diagnostic.append(node("p", `Token · 输入 ${last.input_tokens} / 输出 ${last.output_tokens ?? "无统计"}`));
    for (const attempt of last.errors) diagnostic.append(node("p", attempt.join(" ")));
    for (const hit of last.hits) {
      const memory = hit.memory;
      diagnostic.append(node("p", `${memory.content}\n第 ${memory.turn} 轮 · ${memory.source} · ${hit.score.toFixed(3)}`));
    }
    if (!last.hits.length) diagnostic.append(node("p", "本轮无排序记忆。"));
  } else {
    diagnostic.append(node("p", "完成一次行动后查看。"));
  }
  refreshControls();
}

async function loadView() {
  view = await api("/api/story");
  worlds = view.worlds;
  byId("world").replaceChildren(...worlds.map((world) => new Option(world.name, world.id)));
  if (view.story) byId("world").value = view.story.world;
  updatePlayers(view.story?.player);
  byId("backend").textContent = view.backend === "mock" ? "Mock · 离线演示" : "Remote · 真实模型";
  byId("model-detail").textContent = `${view.model} · ${view.embedding}`;
  render();
}

async function run(operation, pending) {
  if (busy) return;
  busy = true;
  refreshControls();
  byId("feedback").textContent = pending;
  try {
    byId("feedback").textContent = await operation();
  } catch (error) {
    if (error.status === 409) await loadView().catch(() => {});
    byId("feedback").textContent = error.message;
  } finally {
    busy = false;
    refreshControls();
  }
}

function turn(data) {
  run(async () => {
    view = await api("/api/turn", {method: byId("method").value, ...data});
    byId("action-text").value = "";
    render();
    return view.story.history.at(-1)?.model_error || "";
  }, "正在续写…");
}

byId("world").addEventListener("change", () => updatePlayers());
byId("player").addEventListener("change", updateProfile);
byId("slot").addEventListener("change", refreshControls);
byId("start-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (view.story && !window.confirm("开启新故事会替换当前进度，存档位仍可读取。继续吗？")) return;
  run(async () => {
    view = await api("/api/start", {world: byId("world").value, player: byId("player").value});
    render();
    return "";
  }, "正在开启故事…");
});
byId("turn-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = byId("action-text").value.trim();
  if (text) turn({text});
});
byId("fork-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const name = byId("fork-name").value.trim();
  if (!name) return;
  run(async () => {
    view = await api("/api/timelines/fork", {name, point: byId("fork-point").value});
    byId("fork-name").value = "";
    byId("action-text").value = "";
    render();
    return `已开启「${name}」。`;
  }, "正在从分叉点开启时间线…");
});
byId("save").addEventListener("click", () => run(async () => {
  const result = await api(`/api/slots/${byId("slot").value}/save`, {});
  view.slots = result.slots;
  renderSlots();
  return "存档已保存。";
}, "正在保存…"));
byId("load").addEventListener("click", () => run(async () => {
  view = await api(`/api/slots/${byId("slot").value}/load`, {});
  byId("world").value = view.story.world;
  updatePlayers(view.story.player);
  render();
  return "已恢复存档。";
}, "正在读取…"));
refreshControls();
loadView().catch(() => { byId("feedback").textContent = "连接失败，请确认服务器正在运行后刷新。"; });
