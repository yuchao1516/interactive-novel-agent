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
  for (const button of byId("actions").children) button.disabled = busy;
}

function renderSlots() {
  const select = byId("slot");
  for (const option of select.options) {
    const item = view.slots.find(({slot}) => slot === Number(option.value));
    const world = item && worlds.find(({id}) => id === item.world_id);
    option.textContent = item ? `存档 ${option.value} · ${world?.name} · 第 ${item.turn} 轮` : `存档 ${option.value} · 空`;
  }
}

function render() {
  const story = view.story;
  const history = byId("history");
  renderSlots();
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
    block.append(node("p", `第 ${entry.turn} 轮 · ${entry.request}`, "request"), node("p", entry.narrative));
    if (entry.dialogue) block.append(node("p", `${entry.speaker}「${entry.dialogue}」`, "dialogue"));
    if (entry.errors.length) block.append(node("p", entry.errors[0].join(" "), "quiet"));
    history.append(block);
  }
  history.scrollTop = story.history.length ? history.scrollHeight : 0;
  byId("actions").replaceChildren(...story.actions.map(({id, label}) => {
    const button = node("button", label);
    button.type = "button";
    button.addEventListener("click", () => turn({action: id}));
    return button;
  }));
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
