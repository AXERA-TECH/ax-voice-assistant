const $ = (id) => document.getElementById(id);

const voiceFemaleBtn = $("voiceFemaleBtn");
const voiceMaleBtn = $("voiceMaleBtn");
const modeContinuousBtn = $("modeContinuousBtn");
const modeWakeBtn = $("modeWakeBtn");
const vadChip = $("vadChip");
const asrChip = $("asrChip");
const llmChip = $("llmChip");
const ttsChip = $("ttsChip");
const hwChip = $("hwChip");
const connStatus = $("connStatus");
const pipeDetail = $("pipeDetail");
const kpiTtfa = $("kpiTtfa");
const sessionMeta = $("sessionMeta");
const interruptBtn = $("interruptBtn");
const clearChatBtn = $("clearChatBtn");
const orbDeck = $("orbDeck");
const orbBtn = $("orbBtn");
const orbIcon = $("orbIcon");
const stateBadge = $("stateBadge");
const awakeBadge = $("awakeBadge");
const orbDetail = $("orbDetail");
const inLevel = $("inLevel");
const outLevel = $("outLevel");
const micToggleBtn = $("micToggleBtn");
const pttBtn = $("pttBtn");
const standbyWhisper = $("standbyWhisper");
const chatList = $("chatList");
const emptyChat = $("emptyChat");
const quickPrompts = $("quickPrompts");
const textForm = $("textForm");
const textInput = $("textInput");
const envPill = $("envPill");
const resetHomeBtn = $("resetHomeBtn");
const scenesBar = $("scenesBar");
const devicesGrid = $("devicesGrid");
const remindersList = $("remindersList");
const reminderCount = $("reminderCount");
const eventsList = $("eventsList");
const eventCount = $("eventCount");
const deviceGrid = $("deviceGrid");
const toastEl = $("toast");

let ws = null;
let reconnectTimer = null;
let reconnectAttempts = 0;
let currentVoice = "female";
let wakeMode = false;
let isAwake = false;
let micActive = false;
let micStream = null;
let micContext = null;
let micWorklet = null;
let micSource = null;

// 48 kHz streaming PCM playback state (jitter-free Web Audio scheduling)
let playContext = null;
let playTime = 0;
let activeSources = new Set();
let playingTurnId = null;
let outLevelTimer = null;

// Active assistant message DOM element per turn_id
const assistantTurnNodes = new Map();
let lastHomeSnapshot = null;

function toast(message, isError = false) {
  toastEl.textContent = message;
  toastEl.className = "toast show" + (isError ? " error" : "");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { toastEl.className = "toast"; }, 3000);
}

function playWakeChime() {
  try {
    if (!playContext) playContext = new AudioContext({ sampleRate: 48000 });
    if (playContext.state === "suspended") playContext.resume();
    const now = playContext.currentTime;
    const notes = [659.25, 880.0]; // E5 -> A5 crisp pleasant XiaoAi-style two-tone chime
    notes.forEach((freq, idx) => {
      const osc = playContext.createOscillator();
      const gain = playContext.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, now + idx * 0.085);
      gain.gain.setValueAtTime(0.001, now + idx * 0.085);
      gain.gain.exponentialRampToValueAtTime(0.14, now + idx * 0.085 + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, now + idx * 0.085 + 0.14);
      osc.connect(gain);
      gain.connect(playContext.destination);
      osc.start(now + idx * 0.085);
      osc.stop(now + idx * 0.085 + 0.15);
    });
  } catch (_) {}
}

function stopPlayback() {
  for (const src of activeSources) {
    try { src.stop(); } catch (_) {}
  }
  activeSources.clear();
  playingTurnId = null;
  if (playContext) playTime = playContext.currentTime;
  outLevel.style.width = "0%";
}

function playPcm48k(arrayBuffer) {
  const evenBytes = Math.floor(arrayBuffer.byteLength / 2) * 2;
  if (!evenBytes) return;
  const input = new Int16Array(arrayBuffer, 0, evenBytes / 2);
  if (!input.length) return;
  if (!playContext) playContext = new AudioContext({ sampleRate: 48000 });
  if (playContext.state === "suspended") playContext.resume();

  const samples = new Float32Array(input.length);
  let sumSq = 0;
  for (let i = 0; i < input.length; i++) {
    const v = input[i] / 32768;
    samples[i] = v;
    sumSq += v * v;
  }
  const rms = Math.sqrt(sumSq / input.length);
  outLevel.style.width = `${Math.min(100, Math.round(rms * 380))}%`;
  clearTimeout(outLevelTimer);
  outLevelTimer = setTimeout(() => { outLevel.style.width = "0%"; }, 280);

  const buf = playContext.createBuffer(1, samples.length, 48000);
  buf.copyToChannel(samples, 0);
  const src = playContext.createBufferSource();
  src.buffer = buf;
  src.connect(playContext.destination);
  src.onended = () => activeSources.delete(src);
  activeSources.add(src);
  const now = playContext.currentTime;
  playTime = Math.max(now + 0.04, playTime);
  src.start(playTime);
  playTime += buf.duration;
}

function updateSessionMeta() {
  const vLabel = currentVoice === "male" ? "男声 · 沉稳播音" : "女声 · 温柔助手";
  const mLabel = wakeMode ? "唤醒词模式（小爱同学）" : "免唤醒连续对话";
  sessionMeta.textContent = `${mLabel} · ${vLabel} · 支持随时打断`;
  voiceFemaleBtn.classList.toggle("active", currentVoice === "female");
  voiceMaleBtn.classList.toggle("active", currentVoice === "male");
  modeContinuousBtn.classList.toggle("active", !wakeMode);
  modeWakeBtn.classList.toggle("active", wakeMode);
  awakeBadge.classList.toggle("hidden", !wakeMode || !isAwake);
}

function setPipelineState(state, detail) {
  orbDeck.dataset.state = state;
  const stateLabels = {
    idle: ["待命", "🎙"],
    standby: ["待机唤醒", "🌙"],
    listening: ["聆听中", "🎤"],
    asr: ["识别中", "👂"],
    thinking: ["思考中", "🧠"],
    tool: ["控家中", "⚡"],
    speaking: ["播报中", "🔊"],
  };
  const [label, icon] = stateLabels[state] || ["待命", "🎙"];
  stateBadge.textContent = label;
  orbIcon.textContent = icon;
  if (detail) {
    orbDetail.textContent = detail;
    pipeDetail.textContent = detail;
  }
  interruptBtn.disabled = !["asr", "thinking", "tool", "speaking"].includes(state);

  const nodes = ["nodeVad", "nodeAsr", "nodeLlm", "nodeTool", "nodeTts"];
  const wires = ["wire1", "wire2", "wire3", "wire4"];
  nodes.forEach((id) => $(id).classList.remove("active", "done"));
  wires.forEach((id) => $(id).classList.remove("active", "done"));

  const stageOrder = { listening: 0, asr: 1, thinking: 2, tool: 3, speaking: 4 };
  const idx = stageOrder[state];
  if (idx === undefined) {
    if (micActive) $("nodeVad").classList.add("done");
    return;
  }
  for (let i = 0; i < nodes.length; i++) {
    if (i < idx) $(nodes[i]).classList.add("done");
    else if (i === idx) $(nodes[i]).classList.add("active");
  }
  for (let i = 0; i < wires.length; i++) {
    if (i < idx - 1) $(wires[i]).classList.add("done");
    else if (i === idx - 1) $(wires[i]).classList.add("active");
  }
}

function hideEmptyChat() {
  if (emptyChat) emptyChat.classList.add("hidden");
}

function appendSystemNotice(text) {
  hideEmptyChat();
  const wrap = document.createElement("div");
  wrap.className = "msg system";
  const b = document.createElement("div");
  b.className = "bubble";
  b.textContent = text;
  wrap.appendChild(b);
  chatList.appendChild(wrap);
  chatList.scrollTop = chatList.scrollHeight;
}

function appendUserMessage(text, asrMs) {
  hideEmptyChat();
  const wrap = document.createElement("div");
  wrap.className = "msg user";
  const b = document.createElement("div");
  b.className = "bubble";
  b.textContent = text;
  wrap.appendChild(b);
  const meta = document.createElement("div");
  meta.className = "msg-meta";
  meta.textContent = asrMs > 0 ? `语音输入 · ASR ${Math.round(asrMs)} ms` : "文本输入";
  wrap.appendChild(meta);
  chatList.appendChild(wrap);
  chatList.scrollTop = chatList.scrollHeight;
}

function ensureAssistantTurn(turnId) {
  if (assistantTurnNodes.has(turnId)) return assistantTurnNodes.get(turnId);
  hideEmptyChat();
  const wrap = document.createElement("div");
  wrap.className = "msg assistant";
  const toolsEl = document.createElement("div");
  toolsEl.className = "tool-tags";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = "…";
  const meta = document.createElement("div");
  meta.className = "msg-meta";
  wrap.appendChild(toolsEl);
  wrap.appendChild(bubble);
  wrap.appendChild(meta);
  chatList.appendChild(wrap);
  chatList.scrollTop = chatList.scrollHeight;
  const rec = { wrap, toolsEl, bubble, meta, text: "" };
  assistantTurnNodes.set(turnId, rec);
  return rec;
}

function formatToolLabel(name, args) {
  const labels = {
    control_light: "灯光",
    control_ac: "空调",
    control_curtain: "窗帘",
    control_appliance: "家电",
    activate_scene: "场景",
    manage_reminder: "提醒",
    get_home_status: "查询状态",
  };
  const brief = Object.entries(args || {})
    .slice(0, 3)
    .map(([k, v]) => `${k}=${v}`)
    .join(" ");
  return `⚡ ${labels[name] || name}${brief ? " · " + brief : ""}`;
}

/* ---- Smart Home Sandbox Rendering ---- */
const SCENE_ICONS = { home: "🏠", sleep: "🌙", cinema: "🎬", work: "💼", leave: "🚪" };
const DEV_ICONS = { light: "💡", ac: "❄️", curtain: "🪟", tv: "📺", vacuum: "🤖", humidifier: "💧" };
const MODE_ZH = { cool: "制冷", heat: "制热", dry: "除湿", fan: "送风", auto: "自动", quiet: "静音", standard: "标准", turbo: "强力" };
const CT_ZH = { warm: "暖光", neutral: "自然光", cool: "冷白光" };
const VAC_ZH = { docked: "充电待命", cleaning: "清扫中", paused: "已暂停", returning: "回充中" };

function renderHome(home, changedIds = []) {
  if (!home) return;
  lastHomeSnapshot = home;
  const changedSet = new Set(changedIds || []);

  if (home.environment) {
    envPill.textContent = `室内 ${home.environment.indoor_temp_c}°C · ${home.environment.indoor_humidity}%`;
  }

  // Scenes bar
  scenesBar.innerHTML = "";
  for (const s of home.scenes || []) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "scene-btn" + (home.active_scene === s.id ? " active" : "");
    btn.title = s.description;
    btn.textContent = `${SCENE_ICONS[s.id] || "✨"} ${s.name}`;
    btn.onclick = () => sendWsJson({ type: "home_scene", scene: s.id });
    scenesBar.appendChild(btn);
  }

  // Devices grid
  devicesGrid.innerHTML = "";
  const devices = Object.values(home.devices || {});
  for (const dev of devices) {
    const card = document.createElement("div");
    let cls = "dev-card";
    const active =
      dev.kind === "curtain" ? dev.open_pct > 0 :
      dev.kind === "vacuum" ? dev.state === "cleaning" :
      Boolean(dev.on);
    if (active) {
      if (dev.kind === "light" && dev.color_temp === "warm") cls += " warm-glow";
      else if (dev.kind === "light" && dev.color_temp === "cool") cls += " cool-glow";
      else if (dev.kind === "ac" && dev.mode === "cool") cls += " cool-glow";
      else if (dev.kind === "ac" && dev.mode === "heat") cls += " warm-glow";
      else cls += " on";
    }
    if (changedSet.has(dev.id)) cls += " flash";
    card.className = cls;

    let statusText = active ? "已开启" : "已关闭";
    let mainMetric = "";
    let subText = "";
    let barPct = null;

    if (dev.kind === "light") {
      statusText = dev.on ? `${CT_ZH[dev.color_temp] || dev.color_temp}` : "已关闭";
      mainMetric = dev.on ? `${dev.brightness}%` : "OFF";
      subText = "点击切换开关";
      barPct = dev.on ? dev.brightness : 0;
    } else if (dev.kind === "ac") {
      statusText = dev.on ? (MODE_ZH[dev.mode] || dev.mode) : "待机";
      mainMetric = `${dev.temperature}°C`;
      subText = dev.on ? "运行中 · 点击开关" : "点击开启";
      barPct = dev.on ? Math.round(((dev.temperature - 16) / 14) * 100) : 0;
    } else if (dev.kind === "curtain") {
      statusText = dev.open_pct === 0 ? "已拉上" : dev.open_pct === 100 ? "全开" : "半开";
      mainMetric = `${dev.open_pct}%`;
      subText = "点击开/合";
      barPct = dev.open_pct;
    } else if (dev.kind === "vacuum") {
      statusText = VAC_ZH[dev.state] || dev.state;
      mainMetric = `${dev.battery}%`;
      subText = `${MODE_ZH[dev.mode] || dev.mode}模式 · 点击启停`;
      barPct = dev.battery;
    } else if (dev.kind === "humidifier") {
      statusText = dev.on ? "加湿中" : "已关闭";
      mainMetric = `目标 ${dev.target_humidity}%`;
      subText = `当前 ${dev.current_humidity}%`;
      barPct = dev.on ? dev.target_humidity : 0;
    } else if (dev.kind === "tv") {
      statusText = dev.on ? dev.source : "待机";
      mainMetric = dev.on ? `音量 ${dev.volume}` : "OFF";
      subText = "点击开关";
      barPct = dev.on ? dev.volume : 0;
    }

    card.innerHTML = `
      <div class="dev-top">
        <div class="dev-title">
          <span class="dev-icon">${DEV_ICONS[dev.kind] || "⚙️"}</span>
          <div>
            <div class="dev-name">${dev.name}</div>
            <div class="dev-room">${dev.room}</div>
          </div>
        </div>
        <span class="dev-pill">${statusText}</span>
      </div>
      <div class="dev-detail">
        <span>${subText}</span>
        <strong>${mainMetric}</strong>
      </div>
      ${barPct !== null ? `<div class="mini-bar"><i style="width:${barPct}%"></i></div>` : ""}
    `;
    card.onclick = () => {
      if (dev.kind === "curtain") {
        sendWsJson({ type: "home_patch", device_id: dev.id, patch: { open_pct: dev.open_pct > 0 ? 0 : 100 } });
      } else if (dev.kind === "vacuum") {
        sendWsJson({ type: "home_patch", device_id: dev.id, patch: { state: dev.state === "cleaning" ? "docked" : "cleaning" } });
      } else {
        sendWsJson({ type: "home_patch", device_id: dev.id, patch: { on: !dev.on } });
      }
    };
    devicesGrid.appendChild(card);
  }

  // Reminders
  const rems = home.reminders || [];
  reminderCount.textContent = `${rems.length} 项`;
  remindersList.innerHTML = rems.length
    ? rems.map((r) => `<div class="rem-item"><span>🔔 ${r.content}</span><span class="rem-time">${r.time}</span></div>`).join("")
    : `<div class="empty-small" style="padding:8px">暂无提醒事项</div>`;

  // Events log
  const evs = home.events || [];
  eventCount.textContent = String(evs.length);
  eventsList.innerHTML = evs.length
    ? evs.map((e) => `
        <div class="event-row">
          <span class="event-time">${e.at}</span>
          <span class="event-tool">${e.tool}</span>
          <span>${e.summary}</span>
        </div>
      `).join("")
    : `<div class="empty-small">暂无设备控制记录，说出指令后将实时显示工具调用轨迹。</div>`;
}

/* ---- WebSocket Connection & Protocol ---- */
function wsUrl() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${location.host}/ws/voice`;
}

function sendWsJson(obj) {
  if (!ws || ws.readyState !== WebSocket.OPEN) {
    toast("WebSocket 未连接", true);
    return false;
  }
  ws.send(JSON.stringify(obj));
  return true;
}

function connectWs() {
  if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) return;
  connStatus.textContent = "连接中…";
  connStatus.className = "status-text";

  ws = new WebSocket(wsUrl());
  ws.binaryType = "arraybuffer";

  ws.onopen = () => {
    reconnectAttempts = 0;
    connStatus.textContent = "已连接";
    connStatus.className = "status-text ok";
  };

  ws.onclose = () => {
    stopPlayback();
    connStatus.textContent = "已断开";
    connStatus.className = "status-text err";
    if (reconnectAttempts < 8) {
      reconnectAttempts += 1;
      const delay = Math.min(5000, 500 * reconnectAttempts);
      clearTimeout(reconnectTimer);
      reconnectTimer = setTimeout(connectWs, delay);
    }
  };

  ws.onerror = () => {
    connStatus.textContent = "连接异常";
    connStatus.className = "status-text err";
  };

  ws.onmessage = (evt) => {
    if (evt.data instanceof ArrayBuffer) {
      playPcm48k(evt.data);
      return;
    }
    let msg;
    try { msg = JSON.parse(evt.data); } catch (_) { return; }
    handleWsEvent(msg);
  };
}

function handleWsEvent(ev) {
  switch (ev.type) {
    case "ready":
      currentVoice = ev.voice || "female";
      wakeMode = Boolean(ev.wake_mode);
      isAwake = Boolean(ev.awake);
      vadChip.classList.add("on");
      vadChip.title = `VAD: ${ev.vad_backend}`;
      updateSessionMeta();
      if (ev.home) renderHome(ev.home);
      setPipelineState(wakeMode && !isAwake ? "standby" : "idle", wakeMode ? "待机中 · 请说“小爱同学”唤醒" : "已就绪 · 点击开启麦克风或输入文字");
      break;

    case "config_ack":
      currentVoice = ev.voice || currentVoice;
      wakeMode = Boolean(ev.wake_mode);
      isAwake = Boolean(ev.awake);
      updateSessionMeta();
      if (micActive && wakeMode && !isAwake) {
        setPipelineState("standby", "已切换唤醒词模式 · 请说“小爱同学”唤醒");
      }
      break;

    case "state":
      setPipelineState(ev.state || "idle", ev.detail);
      break;

    case "standby_heard":
      isAwake = false;
      updateSessionMeta();
      standbyWhisper.textContent = `待机听到：“${ev.text}”`;
      break;

    case "wake_ack":
      isAwake = true;
      standbyWhisper.textContent = "";
      updateSessionMeta();
      playWakeChime();
      if (!ev.inline_command) {
        appendSystemNotice(`✨ 已唤醒（${ev.heard}）→ ${ev.reply}`);
      } else {
        appendSystemNotice(`✨ 唤醒并直达指令（${ev.heard}）`);
      }
      break;

    case "transcript":
      standbyWhisper.textContent = "";
      appendUserMessage(ev.text, ev.asr_ms || 0);
      ensureAssistantTurn(ev.turn_id);
      break;

    case "tool_call": {
      const node = ensureAssistantTurn(ev.turn_id);
      const tag = document.createElement("span");
      tag.className = "tool-tag";
      tag.textContent = formatToolLabel(ev.name, ev.args);
      node.toolsEl.appendChild(tag);
      chatList.scrollTop = chatList.scrollHeight;
      break;
    }

    case "home_state":
      renderHome(ev.home, ev.changed || []);
      break;

    case "assistant_delta": {
      const node = ensureAssistantTurn(ev.turn_id);
      node.text += ev.delta || "";
      node.bubble.textContent = node.text;
      chatList.scrollTop = chatList.scrollHeight;
      break;
    }

    case "assistant_done": {
      const node = ensureAssistantTurn(ev.turn_id);
      node.text = ev.text || node.text;
      node.bubble.textContent = node.text || "（已执行）";
      chatList.scrollTop = chatList.scrollHeight;
      break;
    }

    case "audio_start":
      if (playingTurnId !== null && playingTurnId !== ev.turn_id) {
        stopPlayback();
      }
      playingTurnId = ev.turn_id ?? null;
      if (ev.ttfa_ms) {
        kpiTtfa.textContent = `${(ev.ttfa_ms / 1000).toFixed(2)} s`;
      }
      break;

    case "turn_metrics": {
      const node = assistantTurnNodes.get(ev.turn_id);
      const parts = [];
      if (ev.asr_ms > 0) parts.push(`ASR ${Math.round(ev.asr_ms)}ms`);
      parts.push(`LLM ${Math.round(ev.llm_ms)}ms (${ev.llm_tps || 0} t/s)`);
      if (ev.tts_first_ms != null) parts.push(`TTS首包 ${Math.round(ev.tts_first_ms)}ms`);
      if (ev.ttfa_ms != null) {
        parts.push(`首音 ${(ev.ttfa_ms / 1000).toFixed(2)}s`);
        kpiTtfa.textContent = `${(ev.ttfa_ms / 1000).toFixed(2)} s`;
      }
      if (ev.audio_s > 0) parts.push(`音频 ${ev.audio_s}s${ev.tts_chunks > 1 ? " (" + ev.tts_chunks + "段)" : ""}`);
      if (ev.llm_ctx_tokens > 0) parts.push(`上下文 ${(ev.llm_ctx_tokens / 1024).toFixed(1)}K`);
      if (node) node.meta.textContent = parts.join(" · ");
      break;
    }

    case "turn_end":
      isAwake = Boolean(ev.awake);
      updateSessionMeta();
      break;

    case "interrupted":
      stopPlayback();
      isAwake = Boolean(ev.awake);
      updateSessionMeta();
      if (ev.reason === "barge_in") {
        appendSystemNotice("⚡ 检测到人声插话，已打断当前播报");
      } else if (ev.reason === "button") {
        setPipelineState("idle", "已打断");
      }
      break;

    case "chat_reset":
      chatList.innerHTML = "";
      chatList.appendChild(emptyChat);
      emptyChat.classList.remove("hidden");
      assistantTurnNodes.clear();
      kpiTtfa.textContent = "—";
      isAwake = Boolean(ev.awake);
      updateSessionMeta();
      toast("已清空对话上下文");
      break;

    case "error":
      toast(ev.message || "服务处理异常", true);
      break;
  }
}

/* ---- Browser Microphone Capture (16kHz PCM16 via AudioWorklet) ---- */
async function startMic() {
  if (micActive) return;
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    toast("当前浏览器页面无法调用麦克风，请使用 HTTPS (:8099) 或 localhost 打开", true);
    return;
  }
  try {
    // Prime playback AudioContext inside user gesture so browser autoplay never blocks TTS!
    if (!playContext) playContext = new AudioContext({ sampleRate: 48000 });
    if (playContext.state === "suspended") await playContext.resume();

    micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        sampleRate: 16000,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    micContext = new AudioContext({ sampleRate: 16000 });
    await micContext.audioWorklet.addModule("pcm-worklet.js");
    micSource = micContext.createMediaStreamSource(micStream);
    micWorklet = new AudioWorkletNode(micContext, "pcm-capture");

    // Accumulate ~64ms (1024 samples = 2048 bytes) per WS frame to keep overhead tiny
    let batch = new Int16Array(0);
    micWorklet.port.onmessage = (e) => {
      const chunk = new Int16Array(e.data);
      let sumSq = 0;
      for (let i = 0; i < chunk.length; i++) {
        const v = chunk[i] / 32768;
        sumSq += v * v;
      }
      const rms = Math.sqrt(sumSq / Math.max(1, chunk.length));
      inLevel.style.width = `${Math.min(100, Math.round(rms * 420))}%`;

      const merged = new Int16Array(batch.length + chunk.length);
      merged.set(batch, 0);
      merged.set(chunk, batch.length);
      batch = merged;
      if (batch.length >= 1024) {
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(batch.buffer.slice(0));
        }
        batch = new Int16Array(0);
      }
    };

    micSource.connect(micWorklet);
    micActive = true;
    micToggleBtn.textContent = "关闭麦克风";
    micToggleBtn.className = "danger";
    pttBtn.disabled = false;
    setPipelineState(
      wakeMode && !isAwake ? "standby" : "idle",
      wakeMode ? "麦克风已开启 · 请说“小爱同学”唤醒" : "麦克风已开启 · 请直接说话（支持随时打断）",
    );
    toast("麦克风已开启");
  } catch (err) {
    toast(`无法开启麦克风：${err.message || err}`, true);
    stopMic();
  }
}

function stopMic() {
  micActive = false;
  if (micWorklet) { try { micWorklet.disconnect(); } catch (_) {} micWorklet = null; }
  if (micSource) { try { micSource.disconnect(); } catch (_) {} micSource = null; }
  if (micContext) { try { micContext.close(); } catch (_) {} micContext = null; }
  if (micStream) {
    micStream.getTracks().forEach((t) => t.stop());
    micStream = null;
  }
  inLevel.style.width = "0%";
  micToggleBtn.textContent = "开启麦克风";
  micToggleBtn.className = "primary";
  pttBtn.disabled = true;
  setPipelineState("idle", "麦克风已关闭");
}

/* ---- Health & AX8860 Hardware Polling ---- */
async function pollHealth() {
  try {
    const resp = await fetch("/health");
    if (!resp.ok) return;
    const h = await resp.json();
    const svc = h.services || {};
    asrChip.classList.toggle("on", Boolean(svc.asr?.ok));
    llmChip.classList.toggle("on", Boolean(svc.llm?.ok));
    ttsChip.classList.toggle("on", Boolean(svc.tts?.ok));

    const dev = h.device || {};
    if (dev.available) {
      hwChip.textContent = `CMM ${dev.cmm_used_gb}/${dev.cmm_total_gb}G · ${dev.npu_temp_c ?? "—"}°C`;
      deviceGrid.innerHTML = `
        <div class="stat-card"><span>芯片平台</span><strong>${dev.chip || "AX8860P"}</strong><small>全离线端侧 4 核 NPU</small></div>
        <div class="stat-card"><span>NPU CMM 显存</span><strong>${dev.cmm_used_gb} / ${dev.cmm_total_gb} GiB</strong><small>ASR + Qwen3.6-35B + VoxCPM2 常驻</small></div>
        <div class="stat-card"><span>OS 内存可用</span><strong>${dev.os_avail_gb} / ${dev.os_total_gb} GiB</strong><small>含 Silero VAD 与编排服务</small></div>
        <div class="stat-card"><span>NPU 最高温度</span><strong>${dev.npu_temp_c ?? "—"} °C</strong><small>DDR 带宽：${dev.ddr_bw_gbps != null ? dev.ddr_bw_gbps.toFixed(1) + " GB/s" : "—"}</small></div>
        <div class="stat-card"><span>语音识别 (ASR)</span><strong>${svc.asr?.ok ? "在线" : "离线"}</strong><small>Qwen3-ASR-1.7B · ${svc.asr?.endpoint || ""}</small></div>
        <div class="stat-card"><span>对话大模型 (LLM)</span><strong>${svc.llm?.ok ? "在线" : "离线"}</strong><small>Qwen3.6-35B-A3B NVFP4${svc.llm?.n_ctx ? " · " + Math.round(svc.llm.n_ctx / 1024) + "K 上下文" : ""} · ${svc.llm?.endpoint || ""}</small></div>
        <div class="stat-card"><span>流式语音合成 (TTS)</span><strong>${svc.tts?.ok ? "在线" : "离线"}</strong><small>VoxCPM2 48kHz PCM · ${svc.tts?.endpoint || ""}</small></div>
        <div class="stat-card"><span>预热状态</span><strong>${h.warmed_up ? "已就绪" : "预热中"}</strong><small>Prefix Cache & 唤醒音已常驻</small></div>
      `;
    }
  } catch (_) {}
}

/* ---- Event Listeners ---- */
voiceFemaleBtn.onclick = () => {
  currentVoice = "female";
  updateSessionMeta();
  sendWsJson({ type: "config", voice: "female" });
  toast("已切换：女声 · 温柔助手");
};
voiceMaleBtn.onclick = () => {
  currentVoice = "male";
  updateSessionMeta();
  sendWsJson({ type: "config", voice: "male" });
  toast("已切换：男声 · 沉稳播音");
};
modeContinuousBtn.onclick = () => {
  wakeMode = false;
  isAwake = true;
  standbyWhisper.textContent = "";
  updateSessionMeta();
  sendWsJson({ type: "config", wake_mode: false });
  toast("已切换：免唤醒连续对话");
};
modeWakeBtn.onclick = () => {
  wakeMode = true;
  isAwake = false;
  updateSessionMeta();
  sendWsJson({ type: "config", wake_mode: true });
  toast("已切换：小爱同学唤醒词模式");
};

micToggleBtn.onclick = () => (micActive ? stopMic() : startMic());
orbBtn.onclick = () => (micActive ? stopMic() : startMic());

pttBtn.onpointerdown = () => {
  if (!micActive) return;
  stopPlayback();
  sendWsJson({ type: "ptt_start" });
  pttBtn.classList.add("primary");
};
const endPtt = () => {
  if (!pttBtn.classList.contains("primary")) return;
  pttBtn.classList.remove("primary");
  sendWsJson({ type: "ptt_stop" });
};
pttBtn.onpointerup = endPtt;
pttBtn.onpointercancel = endPtt;

interruptBtn.onclick = () => {
  stopPlayback();
  sendWsJson({ type: "interrupt", reason: "button" });
};
clearChatBtn.onclick = () => sendWsJson({ type: "reset_chat" });
resetHomeBtn.onclick = () => {
  sendWsJson({ type: "home_reset" });
  toast("全屋设备已恢复初始状态");
};

textForm.onsubmit = (e) => {
  e.preventDefault();
  const txt = textInput.value.trim();
  if (!txt) return;
  if (!playContext) playContext = new AudioContext({ sampleRate: 48000 });
  if (playContext.state === "suspended") playContext.resume();
  stopPlayback();
  if (sendWsJson({ type: "text", text: txt, bypass_wake: true })) {
    textInput.value = "";
  }
};

quickPrompts.addEventListener("click", (e) => {
  const btn = e.target.closest(".quick-chip");
  if (!btn) return;
  const txt = btn.dataset.text;
  if (!txt) return;
  if (!playContext) playContext = new AudioContext({ sampleRate: 48000 });
  if (playContext.state === "suspended") playContext.resume();
  stopPlayback();
  sendWsJson({ type: "text", text: txt, bypass_wake: true });
});

// Right-panel tabs
const tabPairs = [
  ["tabHome", "viewHome"],
  ["tabEvents", "viewEvents"],
  ["tabDevice", "viewDevice"],
];
for (const [tabId, viewId] of tabPairs) {
  $(tabId).onclick = () => {
    for (const [t, v] of tabPairs) {
      $(t).classList.toggle("active", t === tabId);
      $(v).classList.toggle("active", v === viewId);
    }
  };
}

// Init
updateSessionMeta();
connectWs();
pollHealth();
setInterval(pollHealth, 4000);
