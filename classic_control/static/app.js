"use strict";

// ================================================================ 공통
const $ = (id) => document.getElementById(id);
let S = null;                 // 최신 로봇 상태 (WebSocket)
let program = null;           // 현재 프로그램
let programVersion = -1;
let selectedId = null;        // 선택된 웨이포인트 id
let lastEventId = 0;
let jointsBuilt = false;
let cartBuilt = false;
let tableView = localStorage.getItem("tableView") || "joint"; // "joint" | "pose"

const POSE_AXES = [
  { k: "x", label: "X", unit: "mm", hint: "앞/뒤" },
  { k: "y", label: "Y", unit: "mm", hint: "좌/우" },
  { k: "z", label: "Z", unit: "mm", hint: "위/아래" },
  { k: "pitch", label: "Pitch", unit: "°", hint: "기울기" },
  { k: "roll", label: "Roll", unit: "°", hint: "손목 회전" },
];

const MODE_TEXT = {
  disconnected: "연결 안 됨", idle: "대기", moving: "이동 중",
  playing: "재생 중", paused: "일시정지", error: "통신 오류",
};

function toast(msg, isError = false) {
  const t = $("toast");
  t.textContent = msg;
  t.className = "toast" + (isError ? " error" : "");
  clearTimeout(toast._h);
  toast._h = setTimeout(() => t.classList.add("hidden"), isError ? 5000 : 2200);
}

async function api(method, path, body) {
  const opt = { method, headers: {} };
  if (body !== undefined) {
    opt.headers["Content-Type"] = "application/json";
    opt.body = JSON.stringify(body);
  }
  let res;
  try {
    res = await fetch(path, opt);
  } catch (e) {
    toast("서버에 연결할 수 없습니다.", true);
    throw e;
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    let msg = data.detail;
    if (Array.isArray(msg)) msg = msg.map((d) => `${(d.loc || []).slice(-1)[0]}: ${d.msg}`).join("\n");
    toast(msg || `오류 (${res.status})`, true);
    throw new Error(msg);
  }
  if (data && data.program) applyProgram(data);
  return data;
}

const fmt = (v, unit) => (v === undefined || v === null ? "—" : Number(v).toFixed(unit === "%" ? 1 : 1));
const unitTxt = (u) => (u === "deg" ? "°" : "%");
const shortName = (n) => ({ shoulder_pan: "J1 베이스", shoulder_lift: "J2 숄더", elbow_flex: "J3 엘보",
  wrist_flex: "J4 손목굽힘", wrist_roll: "J5 손목회전", gripper: "J6 그리퍼" }[n] || n);

// ================================================================ WebSocket
function connectWs() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onopen = () => $("wsDot").classList.add("on");
  ws.onclose = () => {
    $("wsDot").classList.remove("on");
    setTimeout(connectWs, 1000);
  };
  ws.onmessage = (ev) => {
    S = JSON.parse(ev.data);
    render();
    if (S.program_version !== programVersion) loadProgram();
  };
}

// ================================================================ 렌더링: 상태
function render() {
  const connected = S.connected;
  $("mockBadge").classList.toggle("hidden", !S.mock);
  const mb = $("modeBadge");
  mb.textContent = MODE_TEXT[S.mode] || S.mode;
  mb.className = "badge " + S.mode;
  $("connectBtn").textContent = connected ? "연결 해제" : "연결";
  $("connectBtn").className = connected ? "" : "primary";
  $("portSelect").disabled = connected;
  $("robotId").disabled = connected;
  $("hz").textContent = connected ? `${S.loop_hz} Hz` : "";
  if (!jointsBuilt) {
    $("robotId").value = S.robot_id;
    buildJoints();
    if (program) renderTable();
  }
  updateJoints();
  updateCart();
  updatePlayback();
  updateEvents();
  $("dirtyMark").classList.toggle("hidden", !S.program_dirty);

  const busy = S.mode === "playing" || S.mode === "moving" || S.mode === "paused";
  for (const id of ["recordBtn", "torqueAllOn", "torqueAllOff", "directGo"]) $(id).disabled = !connected;
  $("playBtn").disabled = !connected || busy;
  $("playFromBtn").disabled = !connected || busy || !selectedId;
  $("pauseBtn").disabled = !(S.motion);
  $("stopBtn").disabled = !connected;
}

function buildJoints() {
  const box = $("joints");
  box.innerHTML = "";
  const direct = $("directInputs");
  direct.innerHTML = "";
  for (const n of S.joint_names) {
    const u = S.units[n];
    const el = document.createElement("div");
    el.className = "joint";
    el.id = `j-${n}`;
    el.innerHTML = `
      <div class="joint-top">
        <span class="joint-name">${S.labels[n]}</span>
        <span class="joint-val"><span class="v">—</span><small>${unitTxt(u)}</small></span>
        <label class="switch" title="토크 ON/OFF"><input type="checkbox" class="tq"><span class="track"></span><span class="tql">OFF</span></label>
      </div>
      <div class="joint-bottom">
        <button class="sm jog" data-dir="-1">−</button>
        <div style="flex:1">
          <div class="bar"><div class="sp hidden"></div><div class="cur"></div></div>
          <div class="limits"><span class="lo"></span><span class="hi"></span></div>
        </div>
        <button class="sm jog" data-dir="1">+</button>
      </div>
      <input type="range" class="mock-slider hidden" step="0.5">`;
    el.querySelector(".tq").addEventListener("change", (e) => {
      const on = e.target.checked;
      e.target.checked = !on; // 실제 상태는 서버 응답으로 갱신
      api("POST", "/api/torque", { joints: [n], enabled: on }).catch(() => {});
    });
    el.querySelectorAll(".jog").forEach((b) => b.addEventListener("click", () => {
      const step = parseFloat($("jogStep").value) * parseInt(b.dataset.dir, 10);
      api("POST", "/api/jog", { joint: n, delta: step, speed: num($("jogSpeed"), 20) }).catch(() => {});
    }));
    const slider = el.querySelector(".mock-slider");
    slider.addEventListener("input", () => {
      api("POST", "/api/mock/hand_move", { joint: n, value: parseFloat(slider.value) }).catch(() => {});
    });
    box.appendChild(el);

    const lab = document.createElement("label");
    lab.textContent = `${S.labels[n]} (${unitTxt(u)})`;
    const inp = document.createElement("input");
    inp.type = "number"; inp.step = "0.5"; inp.id = `d-${n}`;
    direct.append(lab, inp);
  }
  jointsBuilt = true;
}

function updateJoints() {
  for (const n of S.joint_names) {
    const el = $(`j-${n}`);
    const v = S.positions[n];
    const tq = !!S.torque[n];
    el.querySelector(".v").textContent = fmt(v, S.units[n]);
    el.classList.toggle("free", S.connected && !tq);
    const cb = el.querySelector(".tq");
    cb.checked = tq;
    cb.disabled = !S.connected;
    el.querySelector(".tql").textContent = tq ? "ON" : "OFF";
    el.querySelectorAll(".jog").forEach((b) => (b.disabled = !S.connected || !!(S.motion && S.motion.kind !== "jog")));

    const lim = S.limits[n];
    if (lim && v !== undefined) {
      const pct = (x) => Math.max(0, Math.min(100, ((x - lim[0]) / (lim[1] - lim[0])) * 100));
      el.querySelector(".cur").style.left = pct(v) + "%";
      const spEl = el.querySelector(".sp");
      if (S.setpoint && S.setpoint[n] !== undefined) {
        spEl.classList.remove("hidden");
        spEl.style.left = pct(S.setpoint[n]) + "%";
      } else spEl.classList.add("hidden");
      el.querySelector(".lo").textContent = lim[0].toFixed(0);
      el.querySelector(".hi").textContent = lim[1].toFixed(0);
    }
    const slider = el.querySelector(".mock-slider");
    const showSlider = S.mock && S.connected && !tq;
    slider.classList.toggle("hidden", !showSlider);
    if (showSlider && lim) {
      slider.min = lim[0]; slider.max = lim[1];
      if (document.activeElement !== slider) slider.value = v;
    }
  }
}

// ================================================================ 직교 좌표
function buildCart() {
  const grid = $("poseGrid");
  grid.innerHTML = "";
  for (const a of [...POSE_AXES, { k: "yaw", label: "Yaw (참고)", unit: "°" }]) {
    const c = document.createElement("div");
    c.className = "pose-cell" + (a.k === "yaw" ? " ref" : "");
    c.innerHTML = `<div class="k">${a.label}</div><div class="v"><span id="pv-${a.k}">—</span><small>${a.unit}</small></div>`;
    grid.appendChild(c);
  }
  const jog = $("cartJog");
  jog.innerHTML = "";
  const inputs = $("cartInputs");
  inputs.innerHTML = "";
  for (const a of POSE_AXES) {
    const box = document.createElement("div");
    box.className = "axis";
    box.innerHTML = `<button class="cj" data-dir="-1">−</button><span>${a.label} <small class="muted">${a.hint}</small></span><button class="cj" data-dir="1">+</button>`;
    box.querySelectorAll(".cj").forEach((b) => b.addEventListener("click", () => {
      const lin = ["x", "y", "z"].includes(a.k);
      const step = parseFloat($(lin ? "cartStepLin" : "cartStepAng").value) * parseInt(b.dataset.dir, 10);
      api("POST", "/api/cart/jog", { axis: a.k, delta: step, speed: num($("cartSpeed"), 20) }).catch(() => {});
    }));
    jog.appendChild(box);

    const lab = document.createElement("label");
    lab.textContent = `${a.label} (${a.unit})`;
    const inp = document.createElement("input");
    inp.type = "number"; inp.step = "0.5"; inp.id = `c-${a.k}`;
    inputs.append(lab, inp);
  }
  cartBuilt = true;
}

function updateCart() {
  const enabled = !!S.kinematics;
  $("cartPanel").classList.toggle("hidden", !enabled);
  $("viewToggle").classList.toggle("hidden", !enabled);
  if (!enabled) return;
  if (!cartBuilt) buildCart();
  for (const k of ["x", "y", "z", "pitch", "roll", "yaw"]) {
    $(`pv-${k}`).textContent = S.pose ? S.pose[k].toFixed(1) : "—";
  }
  const busy = !!(S.motion && S.motion.kind !== "cjog");
  document.querySelectorAll("#cartJog .cj").forEach((b) => (b.disabled = !S.connected || busy));
  $("cartGo").disabled = !S.connected || busy;
}

function updatePlayback() {
  const m = S.motion;
  const st = $("playStatus");
  const bar = $("progressBar");
  $("pauseBtn").textContent = m && m.paused ? "▶ 재개" : "⏸ 일시정지";
  if (document.activeElement !== $("override")) {
    $("override").value = Math.round(S.override * 100);
    $("ovrVal").textContent = Math.round(S.override * 100) + "%";
  }
  if (!m) {
    st.textContent = S.connected ? "대기 중" : "로봇 연결 필요";
    bar.style.width = "0";
  } else if (m.kind === "play") {
    const idx = m.index !== null ? m.index + 1 : "-";
    const loop = m.loops === 0 ? `${m.loop}회째 (무한)` : `${m.loop}/${m.loops}회`;
    let s = `${m.paused ? "⏸ " : ""}포인트 ${idx}/${m.total} · ${m.label} · ${loop}`;
    if (m.dwell_left > 0) s += ` · 대기 ${m.dwell_left.toFixed(1)}s`;
    st.textContent = s;
    bar.style.width = (m.progress * 100).toFixed(1) + "%";
  } else {
    st.textContent = `${m.kind === "jog" ? "조그" : "이동"} 중 ${m.label ? "· " + m.label : ""}`;
    bar.style.width = (m.progress * 100).toFixed(1) + "%";
  }
  // 재생 중인 행 강조
  const activeIdx = m && m.kind === "play" ? m.index : null;
  document.querySelectorAll("#wpTable tbody tr").forEach((tr, i) => tr.classList.toggle("active", i === activeIdx));
}

function updateEvents() {
  const list = $("log");
  let added = false;
  for (const ev of S.events) {
    if (ev.id <= lastEventId) continue;
    lastEventId = ev.id;
    const li = document.createElement("li");
    li.className = ev.level;
    li.innerHTML = `<span class="t">${ev.t}</span>`;
    li.append(document.createTextNode(ev.msg));
    list.prepend(li);
    added = true;
  }
  if (added) while (list.children.length > 200) list.lastChild.remove();
}

// ================================================================ 렌더링: 프로그램
async function loadProgram() {
  const data = await fetch("/api/program").then((r) => r.json());
  applyProgram(data);
}

function applyProgram(data) {
  if (data.version < programVersion) return;
  program = data.program;
  programVersion = data.version;
  if (document.activeElement !== $("progName")) $("progName").value = program.name;
  $("dirtyMark").classList.toggle("hidden", !data.dirty);
  if (selectedId && !program.waypoints.some((w) => w.id === selectedId)) selectedId = null;
  renderTable();
}

function renderTable() {
  const names = S ? S.joint_names : Object.keys(program.waypoints[0]?.joints || {});
  const poseView = tableView === "pose" && S && S.kinematics;
  document.querySelectorAll("#viewToggle button").forEach((b) => b.classList.toggle("on", b.dataset.view === (poseView ? "pose" : "joint")));
  const valueHeads = poseView
    ? POSE_AXES.map((a) => `<th>${a.label} ${a.unit}</th>`).join("") + `<th>${shortName("gripper")}</th>`
    : names.map((n) => `<th>${shortName(n)}</th>`).join("");
  const thead = $("wpTable").querySelector("thead");
  thead.innerHTML = `<tr><th>#</th><th>이름</th><th>방식</th>${valueHeads}
    <th>속도%</th><th>대기s</th><th>동작</th></tr>`;
  const tbody = $("wpTable").querySelector("tbody");
  tbody.innerHTML = "";
  $("emptyMsg").classList.toggle("hidden", program.waypoints.length > 0);

  program.waypoints.forEach((wp, i) => {
    const tr = document.createElement("tr");
    tr.dataset.id = wp.id;
    if (wp.id === selectedId) tr.classList.add("selected");
    const jCell = (n) =>
      `<td><input type="number" step="0.5" data-joint="${n}" value="${wp.joints[n] !== undefined ? wp.joints[n].toFixed(1) : ""}"></td>`;
    const valueCells = poseView
      ? POSE_AXES.map((a) =>
          `<td><input type="number" step="0.5" data-pose="${a.k}" value="${wp.pose ? wp.pose[a.k].toFixed(1) : ""}"></td>`).join("") + jCell("gripper")
      : names.map(jCell).join("");
    tr.innerHTML = `
      <td>${i + 1}</td>
      <td><input class="name" data-f="name"></td>
      <td><select data-f="motion" title="이 포인트로 가는 방법">
        <option value="MoveJ"${wp.motion === "MoveJ" ? " selected" : ""}>MoveJ</option>
        <option value="MoveL"${wp.motion === "MoveL" ? " selected" : ""}>MoveL</option>
      </select></td>
      ${valueCells}
      <td><input class="short" type="number" min="1" max="100" data-f="speed" value="${wp.speed}"></td>
      <td><input class="short" type="number" min="0" step="0.1" data-f="dwell" value="${wp.dwell}"></td>
      <td><div class="acts">
        <button class="sm" data-a="goto" title="이 포인트로 이동">이동</button>
        <button class="sm" data-a="retouch" title="현재 로봇 위치로 덮어쓰기">갱신</button>
        <button class="sm" data-a="up" title="위로">▲</button>
        <button class="sm" data-a="down" title="아래로">▼</button>
        <button class="sm" data-a="dup" title="복제">⧉</button>
        <button class="sm" data-a="del" title="삭제">✕</button>
      </div></td>`;
    tr.querySelector('[data-f="name"]').value = wp.name;

    tr.addEventListener("click", (e) => {
      if (e.target.closest("input,button,select")) return;
      selectedId = selectedId === wp.id ? null : wp.id;
      document.querySelectorAll("#wpTable tbody tr").forEach((r) => r.classList.toggle("selected", r.dataset.id === selectedId));
      if (S) render();
    });
    tr.querySelectorAll("[data-f]").forEach((inp) => inp.addEventListener("change", () => {
      const f = inp.dataset.f;
      const val = f === "name" || f === "motion" ? inp.value : parseFloat(inp.value);
      api("PATCH", `/api/program/waypoints/${wp.id}`, { [f]: val }).catch(() => loadProgram());
    }));
    tr.querySelectorAll("input[data-pose]").forEach((inp) => inp.addEventListener("change", () => {
      const v = parseFloat(inp.value);
      if (Number.isNaN(v)) return loadProgram();
      api("PATCH", `/api/program/waypoints/${wp.id}`, { pose: { [inp.dataset.pose]: v } }).catch(() => loadProgram());
    }));
    tr.querySelectorAll("input[data-joint]").forEach((inp) => inp.addEventListener("change", () => {
      const v = parseFloat(inp.value);
      if (Number.isNaN(v)) return loadProgram();
      api("PATCH", `/api/program/waypoints/${wp.id}`, { joints: { [inp.dataset.joint]: v } }).catch(() => loadProgram());
    }));
    tr.querySelectorAll("button[data-a]").forEach((b) => b.addEventListener("click", () => wpAction(b.dataset.a, wp)));
    tbody.appendChild(tr);
  });
  if (S) updatePlayback();
}

function wpAction(a, wp) {
  const base = `/api/program/waypoints/${wp.id}`;
  const ignore = () => {};
  switch (a) {
    case "goto": return api("POST", `${base}/goto`, {}).catch(ignore);
    case "retouch":
      if (!confirm(`'${wp.name}'을(를) 현재 로봇 위치로 덮어쓸까요?`)) return;
      return api("POST", `${base}/retouch`).catch(ignore);
    case "up": return api("POST", `${base}/move`, { offset: -1 }).catch(ignore);
    case "down": return api("POST", `${base}/move`, { offset: 1 }).catch(ignore);
    case "dup": return api("POST", `${base}/duplicate`).catch(ignore);
    case "del":
      if (!confirm(`'${wp.name}' 포인트를 삭제할까요?`)) return;
      return api("DELETE", base).catch(ignore);
  }
}

// ================================================================ 파일
async function refreshFiles() {
  const files = await fetch("/api/programs").then((r) => r.json());
  const ul = $("fileList");
  ul.innerHTML = files.length ? "" : '<li class="muted">저장된 프로그램이 없습니다.</li>';
  for (const f of files) {
    const li = document.createElement("li");
    const nm = document.createElement("span");
    nm.className = "fname";
    nm.title = `수정: ${f.modified}`;
    nm.textContent = `${f.name} (${f.waypoints ?? "?"})`;
    const load = document.createElement("button");
    load.className = "sm"; load.textContent = "열기";
    load.onclick = async () => {
      if (S && S.program_dirty && !confirm("저장하지 않은 변경이 있습니다. 버리고 불러올까요?")) return;
      await api("POST", "/api/programs/load", { name: f.name }).catch(() => {});
    };
    const del = document.createElement("button");
    del.className = "sm"; del.textContent = "✕"; del.title = "파일 삭제";
    del.onclick = async () => {
      if (!confirm(`파일 '${f.name}'을(를) 삭제할까요? 되돌릴 수 없습니다.`)) return;
      await api("DELETE", `/api/programs/${encodeURIComponent(f.name)}`).catch(() => {});
      refreshFiles();
    };
    li.append(nm, load, del);
    ul.appendChild(li);
  }
}

// ================================================================ 이벤트 연결
function num(el, def) {
  const v = parseFloat(el.value);
  return Number.isNaN(v) ? def : v;
}

async function refreshPorts() {
  const ports = await fetch("/api/ports").then((r) => r.json()).catch(() => []);
  const sel = $("portSelect");
  const cur = sel.value || (S && S.port) || ports[0]?.device || "";
  sel.innerHTML = "";
  const devices = ports.map((p) => p.device);
  if (!devices.includes(cur)) ports.unshift({ device: cur, description: "(목록에 없음)" });
  for (const p of ports) {
    const o = document.createElement("option");
    o.value = p.device;
    o.textContent = `${p.device} — ${p.description}`;
    sel.appendChild(o);
  }
  sel.value = cur;
}

async function record() {
  if (!S || !S.connected) return;
  let index = null;
  if ($("insertPos").value === "after" && selectedId) {
    index = program.waypoints.findIndex((w) => w.id === selectedId) + 1;
  }
  const res = await api("POST", "/api/program/waypoints", {
    speed: num($("newSpeed"), 50), dwell: num($("newDwell"), 0), index, motion: $("newMotion").value,
  }).catch(() => null);
  if (res && res.waypoint) {
    if (index !== null) {
      selectedId = res.waypoint.id;
      renderTable();
    }
    toast(`${res.waypoint.name} 기록됨`);
  }
}

function bind() {
  $("refreshPorts").onclick = refreshPorts;
  $("connectBtn").onclick = async () => {
    const btn = $("connectBtn");
    btn.disabled = true;
    try {
      if (S && S.connected) {
        if (S.mode !== "disconnected" && !confirm("연결을 해제할까요?\n토크가 꺼지므로 팔을 손으로 잡아 주세요.")) return;
        await api("POST", "/api/disconnect");
      } else {
        btn.textContent = "연결 중…";
        await api("POST", "/api/connect", { port: $("portSelect").value, robot_id: $("robotId").value.trim() });
      }
    } catch (e) { /* toast 표시됨 */ } finally { btn.disabled = false; }
  };
  $("torqueAllOn").onclick = () => api("POST", "/api/torque", { joints: null, enabled: true }).catch(() => {});
  $("torqueAllOff").onclick = () => {
    if (!confirm("전체 토크를 끕니다.\n팔이 중력으로 처질 수 있으니 반드시 손으로 잡고 있는지 확인하세요.")) return;
    api("POST", "/api/torque", { joints: null, enabled: false }).catch(() => {});
  };

  $("directFill").onclick = () => {
    if (!S) return;
    for (const n of S.joint_names) if (S.positions[n] !== undefined) $(`d-${n}`).value = S.positions[n].toFixed(1);
  };
  $("directGo").onclick = () => {
    const joints = {};
    for (const n of S.joint_names) {
      const v = parseFloat($(`d-${n}`).value);
      if (!Number.isNaN(v)) joints[n] = v;
    }
    if (!Object.keys(joints).length) return toast("값을 입력하세요 ('현재값 채우기' 후 수정).", true);
    api("POST", "/api/move", { joints, speed: num($("directSpeed"), 20) }).catch(() => {});
  };

  $("cartFill").onclick = () => {
    if (!S || !S.pose) return;
    for (const a of POSE_AXES) $(`c-${a.k}`).value = S.pose[a.k].toFixed(1);
  };
  $("cartGo").onclick = () => {
    const pose = {};
    for (const a of POSE_AXES) {
      const v = parseFloat($(`c-${a.k}`).value);
      if (!Number.isNaN(v)) pose[a.k] = v;
    }
    if (!Object.keys(pose).length) return toast("값을 입력하세요 ('현재값 채우기' 후 수정).", true);
    api("POST", "/api/cart/move", { pose, speed: num($("cartMoveSpeed"), 20), motion: $("cartMotion").value }).catch(() => {});
  };
  document.querySelectorAll("#viewToggle button").forEach((b) => b.addEventListener("click", () => {
    tableView = b.dataset.view;
    localStorage.setItem("tableView", tableView);
    if (program) renderTable();
  }));

  $("recordBtn").onclick = record;
  $("progName").addEventListener("change", () => api("PUT", "/api/program/meta", { name: $("progName").value.trim() }).catch(() => {}));

  const playOpts = (start) => ({ start_index: start, loops: Math.max(0, Math.floor(num($("loops"), 1))), step_mode: $("stepMode").checked });
  $("playBtn").onclick = () => api("POST", "/api/play", playOpts(0)).catch(() => {});
  $("playFromBtn").onclick = () => {
    const idx = program.waypoints.findIndex((w) => w.id === selectedId);
    if (idx < 0) return toast("시작할 포인트를 표에서 선택하세요.", true);
    api("POST", "/api/play", playOpts(idx)).catch(() => {});
  };
  $("pauseBtn").onclick = () => api("POST", S.motion && S.motion.paused ? "/api/resume" : "/api/pause").catch(() => {});
  $("stopBtn").onclick = () => api("POST", "/api/stop").catch(() => {});
  $("override").addEventListener("input", () => {
    const v = parseInt($("override").value, 10);
    $("ovrVal").textContent = v + "%";
    api("POST", "/api/override", { value: v / 100 }).catch(() => {});
  });

  $("saveBtn").onclick = async () => {
    const name = $("progName").value.trim();
    if (!name) return toast("프로그램 이름을 입력하세요.", true);
    await api("POST", "/api/programs/save", { name }).catch(() => {});
    refreshFiles();
  };
  $("saveAsBtn").onclick = async () => {
    const name = prompt("저장할 이름", $("progName").value.trim());
    if (!name) return;
    await api("POST", "/api/programs/save", { name: name.trim() }).catch(() => {});
    refreshFiles();
  };
  $("newBtn").onclick = async () => {
    if (S && S.program_dirty && !confirm("저장하지 않은 변경이 있습니다. 새 프로그램을 만들까요?")) return;
    selectedId = null;
    await api("POST", "/api/program/new", {}).catch(() => {});
  };

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      api("POST", "/api/stop").catch(() => {});
      return;
    }
    if (e.target.closest("input,select,textarea") || e.ctrlKey || e.altKey || e.metaKey) return;
    if (e.key === "r" || e.key === "R") { e.preventDefault(); record(); }
  });
}

// ================================================================ 시작
bind();
refreshPorts();
refreshFiles();
loadProgram();
connectWs();
