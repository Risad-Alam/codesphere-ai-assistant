(() => {
  "use strict";

  const currentScript = document.currentScript;
  const scriptOrigin =
    currentScript && currentScript.src
      ? new URL(currentScript.src).origin
      : window.location.origin;

  const API_BASE = (
    (currentScript && currentScript.dataset.apiUrl) ||
    scriptOrigin ||
    "http://127.0.0.1:8000"
  ).replace(/\/+$/, "");

  const STORAGE_SESSION_KEY = "coding_club_assistant_session_id";
  const STORAGE_PROVIDER_KEY = "coding_club_assistant_provider";
  const STORAGE_SIZE_KEY = "coding_club_assistant_size";
  const STORAGE_THEME_KEY = "coding_club_assistant_theme";
  const STORAGE_LAUNCHER_POS_KEY = "coding_club_assistant_launcher_pos";

  let pendingSessionPromise = null;

  async function ensureSessionId(forceNew = false) {
    let id = forceNew ? null : localStorage.getItem(STORAGE_SESSION_KEY);
    if (!id || !id.includes(".")) {
      if (!forceNew && pendingSessionPromise) {
        return pendingSessionPromise;
      }
      const fetchSession = (async () => {
        const res = await fetch(`${API_BASE}/session`, { method: "POST" });
        if (!res.ok) {
          throw new Error(`Failed to initialize session (HTTP ${res.status})`);
        }
        const data = await res.json();
        if (!data || typeof data.session_id !== "string" || !data.session_id) {
          throw new Error("Invalid session response: missing session_id");
        }
        localStorage.setItem(STORAGE_SESSION_KEY, data.session_id);
        return data.session_id;
      })();
      if (!forceNew) {
        pendingSessionPromise = fetchSession.finally(() => {
          pendingSessionPromise = null;
        });
        return pendingSessionPromise;
      }
      return fetchSession;
    }
    return id;
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function formatInline(text) {
    return escapeHtml(text)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\n/g, "<br>");
  }

  function formatMessage(text) {
    const codeBlockRe = /```(?:\w+)?\n?([\s\S]*?)```/g;
    let out = "";
    let lastIndex = 0;
    let match;
    while ((match = codeBlockRe.exec(text)) !== null) {
      if (match.index > lastIndex) {
        out += formatInline(text.slice(lastIndex, match.index));
      }
      out += `<div class="code-block"><button type="button" class="copy-code-btn" title="Copy code">Copy</button><pre><code>${escapeHtml(match[1])}</code></pre></div>`;
      lastIndex = codeBlockRe.lastIndex;
    }
    if (lastIndex < text.length) {
      out += formatInline(text.slice(lastIndex));
    }
    return out;
  }

  const host = document.createElement("div");
  host.id = "coding-club-bot-root";
  const shadow = host.attachShadow({ mode: "open" });

  shadow.innerHTML = `
    <style>
      :host {
        all: initial;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
        --bg-panel: #0e2033;
        --bg-surface: #142d45;
        --bg-input: #0a1726;
        --bg-code: #07111c;
        --border: #244463;
        --text-main: #f5f7fb;
        --text-muted: #b6c4d4;
        --bot-msg-bg: #142d45;
        --bot-msg-text: #f5f7fb;
        --accent: #e34d30;
        --accent-dark: #c83c23;
      }

      :host([data-theme="light"]) {
        --bg-panel: #ffffff;
        --bg-surface: #f5f7fb;
        --bg-input: #ffffff;
        --bg-code: #fff0eb;
        --border: #e8edf2;
        --text-main: #142d45;
        --text-muted: #748396;
        --bot-msg-bg: #f5f7fb;
        --bot-msg-text: #24394d;
      }

      .launcher {
        position: fixed;
        bottom: 24px;
        right: 24px;
        z-index: 99999;
        width: 60px;
        height: 60px;
        border-radius: 50%;
        border: none;
        background: linear-gradient(135deg, var(--accent), var(--accent-dark));
        color: #ffffff;
        cursor: grab;
        touch-action: none;
        user-select: none;
        box-shadow: 0 10px 28px rgba(227, 77, 48, 0.42);
        display: flex;
        align-items: center;
        justify-content: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
      }

      .launcher:active {
        cursor: grabbing;
      }

      .launcher:hover {
        transform: translateY(-2px) scale(1.04);
        box-shadow: 0 14px 34px rgba(200, 60, 35, 0.52);
      }

      .launcher svg {
        width: 28px;
        height: 28px;
      }

      .panel {
        position: fixed;
        bottom: 96px;
        right: 24px;
        z-index: 100000;
        width: 400px;
        height: 560px;
        min-width: 280px;
        min-height: 320px;
        max-width: calc(100vw - 16px);
        max-height: calc(100vh - 16px);
        max-height: calc(100dvh - 16px);
        background: var(--bg-panel);
        color: var(--text-main);
        border: 1px solid var(--border);
        border-radius: 16px;
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
        display: none;
        flex-direction: column;
        overflow: hidden;
      }

      .panel.open {
        display: flex;
        animation: popIn 0.18s ease-out;
      }

      .panel.expanded {
        width: min(760px, calc(100vw - 32px)) !important;
        height: min(82vh, calc(100vh - 32px)) !important;
        height: min(82dvh, calc(100dvh - 32px)) !important;
      }

      @keyframes popIn {
        from { opacity: 0; transform: translateY(10px) scale(0.97); }
        to { opacity: 1; transform: translateY(0) scale(1); }
      }

      .resizer {
        position: absolute;
        z-index: 10;
        touch-action: none;
      }
      .resizer.n  { top: -3px; left: 10px; right: 10px; height: 7px; cursor: ns-resize; }
      .resizer.s  { bottom: -3px; left: 10px; right: 10px; height: 7px; cursor: ns-resize; }
      .resizer.e  { right: -3px; top: 10px; bottom: 10px; width: 7px; cursor: ew-resize; }
      .resizer.w  { left: -3px; top: 10px; bottom: 10px; width: 7px; cursor: ew-resize; }
      .resizer.nw { top: -3px; left: -3px; width: 14px; height: 14px; cursor: nwse-resize; }
      .resizer.ne { top: -3px; right: -3px; width: 14px; height: 14px; cursor: nesw-resize; }
      .resizer.sw { bottom: -3px; left: -3px; width: 14px; height: 14px; cursor: nesw-resize; }
      .resizer.se { bottom: -3px; right: -3px; width: 14px; height: 14px; cursor: nwse-resize; }

      .resizer.nw::after {
        content: "";
        position: absolute;
        top: 6px;
        left: 6px;
        width: 6px;
        height: 6px;
        border-top: 2px solid var(--text-muted);
        border-left: 2px solid var(--text-muted);
        opacity: 0.55;
      }

      .header {
        background: var(--bg-surface);
        padding: 10px 12px 10px 16px;
        display: flex;
        flex-direction: column;
        border-bottom: 1px solid var(--border);
        cursor: grab;
        user-select: none;
        touch-action: none;
      }

      .header:active {
        cursor: grabbing;
      }

      .header-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        min-width: 0;
      }

      .header-title {
        display: flex;
        align-items: center;
        gap: 8px;
        font-weight: 600;
        font-size: 13.5px;
        min-width: 0;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
      }

      .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: var(--accent);
        flex-shrink: 0;
      }

      .header-controls {
        display: flex;
        align-items: center;
        gap: 4px;
        flex-shrink: 0;
      }

      .model-picker {
        position: relative;
        min-width: 0;
        flex: 1;
      }

      .model-box {
        width: 100%;
        max-width: 220px;
        background: var(--bg-input);
        color: var(--text-main);
        border: 1px solid var(--border);
        border-radius: 9px;
        padding: 7px 10px;
        font-size: 12px;
        font-weight: 500;
        cursor: pointer;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 6px;
        text-align: left;
      }

      .model-box:hover {
        border-color: var(--accent);
      }

      .model-box-label {
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
      }

      .model-menu {
        position: absolute;
        bottom: calc(100% + 6px);
        left: 0;
        min-width: 220px;
        max-width: min(290px, calc(100vw - 48px));
        max-height: 180px;
        overflow-y: auto;
        background: var(--bg-panel);
        border: 1px solid var(--border);
        border-radius: 10px;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.35);
        padding: 4px;
        display: none;
        flex-direction: column;
        gap: 2px;
        z-index: 30;
      }

      .model-menu.open {
        display: flex;
      }

      .model-option {
        background: transparent;
        color: var(--text-main);
        border: none;
        border-radius: 7px;
        padding: 7px 10px;
        font-size: 12px;
        text-align: left;
        cursor: pointer;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
      }

      .model-option:hover:not(:disabled) {
        background: var(--bg-surface);
      }

      .model-option.active {
        background: var(--accent-dark);
        color: #ffffff;
      }

      .model-option:disabled {
        opacity: 0.45;
        cursor: not-allowed;
      }

      .icon-btn {
        background: transparent;
        border: 1px solid var(--border);
        color: var(--text-muted);
        border-radius: 8px;
        padding: 4px 7px;
        font-size: 12px;
        cursor: pointer;
        line-height: 1.2;
      }

      .icon-btn:hover {
        background: var(--border);
        color: var(--text-main);
      }

      .messages {
        flex: 1;
        overflow-y: auto;
        padding: 14px;
        display: flex;
        flex-direction: column;
        gap: 10px;
      }

      .msg {
        max-width: 86%;
        padding: 10px 12px;
        border-radius: 12px;
        font-size: 13.5px;
        line-height: 1.48;
        word-wrap: break-word;
      }

      .msg.user {
        align-self: flex-end;
        background: var(--accent-dark);
        color: #ffffff;
        border-bottom-right-radius: 4px;
      }

      .msg.bot {
        align-self: flex-start;
        background: var(--bot-msg-bg);
        color: var(--bot-msg-text);
        border: 1px solid var(--border);
        border-bottom-left-radius: 4px;
      }

      .msg.warning {
        background: rgba(245, 158, 11, 0.14);
        border-color: #f59e0b;
        color: #fbbf24;
      }

      :host([data-theme="light"]) .msg.warning {
        background: #fef3c7;
        border-color: #d97706;
        color: #92400e;
      }

      .code-block {
        position: relative;
        margin: 6px 0;
      }

      .copy-code-btn {
        position: absolute;
        top: 6px;
        right: 6px;
        background: var(--bg-surface);
        color: var(--text-muted);
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 11px;
        cursor: pointer;
        z-index: 2;
      }

      .copy-code-btn:hover {
        color: var(--text-main);
        border-color: var(--accent);
      }

      .copy-code-btn.copied {
        background: var(--accent-dark);
        color: #ffffff;
        border-color: var(--accent-dark);
      }

      .msg pre {
        background: var(--bg-code);
        padding: 28px 10px 10px 10px;
        border-radius: 8px;
        overflow-x: auto;
        margin: 0;
        font-size: 12px;
      }

      .msg code {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        background: var(--bg-code);
        padding: 1px 4px;
        border-radius: 4px;
        font-size: 12px;
      }

      .msg pre code {
        background: transparent;
        padding: 0;
      }

      .input-bar {
        padding: 10px 12px;
        background: var(--bg-surface);
        border-top: 1px solid var(--border);
        display: flex;
        flex-direction: column;
        gap: 8px;
      }

      .input-bar textarea {
        width: 100%;
        box-sizing: border-box;
        background: var(--bg-input);
        color: var(--text-main);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 9px 12px;
        font-family: inherit;
        font-size: 13.5px;
        line-height: 1.4;
        resize: none;
        min-height: 20px;
        max-height: 120px;
        overflow-y: auto;
        outline: none;
      }

      .input-actions {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
      }

      .input-bar textarea:focus {
        border-color: var(--accent);
      }

      .send-btn {
        background: var(--accent);
        color: #ffffff;
        border: none;
        border-radius: 10px;
        padding: 9px 14px;
        font-weight: 600;
        font-size: 13px;
        cursor: pointer;
        flex-shrink: 0;
      }

      .send-btn:disabled {
        opacity: 0.5;
        cursor: not-allowed;
      }

      @media (max-width: 480px) {
        .panel {
          left: 12px !important;
          right: 12px !important;
          top: auto !important;
          bottom: 88px !important;
          width: calc(100vw - 24px) !important;
          max-height: calc(100vh - 104px) !important;
          max-height: calc(100dvh - 104px) !important;
          height: min(70vh, calc(100vh - 104px)) !important;
          height: min(70dvh, calc(100dvh - 104px)) !important;
        }
        .launcher {
          left: auto !important;
          top: auto !important;
          right: 16px !important;
          bottom: 16px !important;
        }
      }
    </style>

    <div class="panel" id="panel" role="dialog" aria-label="CodeSphere Assistant">
      <div class="resizer n" data-dir="n"></div>
      <div class="resizer s" data-dir="s"></div>
      <div class="resizer e" data-dir="e"></div>
      <div class="resizer w" data-dir="w"></div>
      <div class="resizer nw" data-dir="nw" title="Drag any edge or corner to resize"></div>
      <div class="resizer ne" data-dir="ne"></div>
      <div class="resizer sw" data-dir="sw"></div>
      <div class="resizer se" data-dir="se"></div>

      <div class="header" id="header">
        <div class="header-top">
          <div class="header-title">
            <span class="status-dot"></span>
            <span>CodeSphere Assistant</span>
          </div>
          <div class="header-controls">
            <button class="icon-btn" id="themeBtn" title="Toggle light/dark theme">☀</button>
            <button class="icon-btn" id="expandBtn" title="Expand / restore size">⛶</button>
            <button class="icon-btn" id="newChatBtn" title="New conversation">New</button>
            <button class="icon-btn" id="closeBtn" title="Close">✕</button>
          </div>
        </div>
      </div>

      <div class="messages" id="messages">
        <div class="msg bot">
          Hi! I'm the CodeSphere Assistant. Drag any edge or corner to resize me, drag the header to move me, or switch models anytime.
        </div>
      </div>

      <form class="input-bar" id="chatForm">
        <textarea
          id="chatInput"
          rows="1"
          maxlength="2000"
          placeholder="Ask CodeSphere Assistant..."
          required
        ></textarea>
        <div class="input-actions">
          <div class="model-picker" id="modelPicker">
            <div class="model-menu" id="modelMenu" role="listbox" aria-label="Select AI model">
              <button type="button" class="model-option active" data-provider="nvidia">NVIDIA Nemotron 3 Ultra</button>
              <button type="button" class="model-option" data-provider="gemini">Google Gemini 3.5 Flash Lite</button>
              <button type="button" class="model-option" data-provider="ollama">Ollama (Local)</button>
            </div>
            <button type="button" class="model-box" id="modelBoxBtn" aria-haspopup="listbox" aria-expanded="false" title="Switch AI model">
              <span class="model-box-label" id="modelBoxLabel">NVIDIA Nemotron 3 Ultra</span>
              <span>▾</span>
            </button>
          </div>
          <button class="send-btn" id="sendBtn" type="submit">Send</button>
        </div>
      </form>
    </div>

    <button class="launcher" id="launcher" aria-label="Open CodeSphere Assistant" title="CodeSphere Assistant">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"
           stroke-linecap="round" stroke-linejoin="round">
        <rect x="3" y="11" width="18" height="10" rx="2" />
        <circle cx="12" cy="5" r="2" />
        <path d="M12 7v4" />
        <line x1="8" y1="16" x2="8" y2="16" />
        <line x1="16" y1="16" x2="16" y2="16" />
      </svg>
    </button>
  `;

  function mountWidget() {
    if (!document.body) return;
    if (!document.getElementById("coding-club-bot-root")) {
      document.body.appendChild(host);
    }
  }

  if (document.body) {
    mountWidget();
  } else {
    document.addEventListener("DOMContentLoaded", mountWidget);
  }

  const launcher = shadow.getElementById("launcher");
  const panel = shadow.getElementById("panel");
  const header = shadow.getElementById("header");
  const resizers = shadow.querySelectorAll(".resizer");
  const themeBtn = shadow.getElementById("themeBtn");
  const expandBtn = shadow.getElementById("expandBtn");
  const closeBtn = shadow.getElementById("closeBtn");
  const newChatBtn = shadow.getElementById("newChatBtn");
  const modelPicker = shadow.getElementById("modelPicker");
  const modelBoxBtn = shadow.getElementById("modelBoxBtn");
  const modelBoxLabel = shadow.getElementById("modelBoxLabel");
  const modelMenu = shadow.getElementById("modelMenu");
  const messagesEl = shadow.getElementById("messages");
  const chatForm = shadow.getElementById("chatForm");
  const chatInput = shadow.getElementById("chatInput");
  const sendBtn = shadow.getElementById("sendBtn");

  let sessionId = localStorage.getItem(STORAGE_SESSION_KEY);
  let isStreaming = false;

  const savedTheme = localStorage.getItem(STORAGE_THEME_KEY) || "dark";
  if (savedTheme === "light") {
    host.setAttribute("data-theme", "light");
    themeBtn.textContent = "🌙";
  }

  themeBtn.addEventListener("click", () => {
    const isLight = host.getAttribute("data-theme") === "light";
    if (isLight) {
      host.removeAttribute("data-theme");
      themeBtn.textContent = "☀";
      localStorage.setItem(STORAGE_THEME_KEY, "dark");
    } else {
      host.setAttribute("data-theme", "light");
      themeBtn.textContent = "🌙";
      localStorage.setItem(STORAGE_THEME_KEY, "light");
    }
  });

  try {
    const savedSize = JSON.parse(localStorage.getItem(STORAGE_SIZE_KEY) || "null");
    if (savedSize && savedSize.width && savedSize.height) {
      panel.style.width = `${savedSize.width}px`;
      panel.style.height = `${savedSize.height}px`;
    }
  } catch {
    // Ignore invalid stored size
  }

  function clampPanelToViewport() {
    if (window.innerWidth <= 480) return;
    const rect = panel.getBoundingClientRect();
    const maxLeft = Math.max(8, window.innerWidth - rect.width - 8);
    const maxTop = Math.max(8, window.innerHeight - rect.height - 8);
    const clampedLeft = clamp(rect.left, 8, maxLeft);
    const clampedTop = clamp(rect.top, 8, maxTop);
    if (clampedLeft !== rect.left || clampedTop !== rect.top) {
      panel.style.right = "auto";
      panel.style.bottom = "auto";
      panel.style.left = `${clampedLeft}px`;
      panel.style.top = `${clampedTop}px`;
    }
  }

  expandBtn.addEventListener("click", () => {
    const expanded = panel.classList.toggle("expanded");
    expandBtn.textContent = expanded ? "🗗" : "⛶";
    if (expanded) {
      clampPanelToViewport();
    }
  });

  // 8-way resize from any edge or corner
  const MIN_W = 280;
  const MIN_H = 320;
  let resizeDir = null;
  let startX = 0;
  let startY = 0;
  let startW = 0;
  let startH = 0;
  let startLeft = 0;
  let startTop = 0;

  function clamp(val, min, max) {
    return Math.min(Math.max(val, min), max);
  }

  resizers.forEach((handle) => {
    handle.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      try {
        handle.setPointerCapture(e.pointerId);
      } catch {}
      resizeDir = handle.dataset.dir;
      panel.classList.remove("expanded");
      expandBtn.textContent = "⛶";
      const rect = panel.getBoundingClientRect();
      panel.style.right = "auto";
      panel.style.bottom = "auto";
      panel.style.left = `${rect.left}px`;
      panel.style.top = `${rect.top}px`;
      startX = e.clientX;
      startY = e.clientY;
      startW = rect.width;
      startH = rect.height;
      startLeft = rect.left;
      startTop = rect.top;
    });
  });

  let isDragging = false;
  let dragOffsetX = 0;
  let dragOffsetY = 0;

  header.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    if (e.target.closest("button, select, option")) return;
    try {
      header.setPointerCapture(e.pointerId);
    } catch {}
    isDragging = true;
    const rect = panel.getBoundingClientRect();
    dragOffsetX = e.clientX - rect.left;
    dragOffsetY = e.clientY - rect.top;
    panel.style.right = "auto";
    panel.style.bottom = "auto";
    panel.style.left = `${rect.left}px`;
    panel.style.top = `${rect.top}px`;
  });

  // Draggable floating bot icon (click vs drag threshold)
  let isLauncherDragging = false;
  let launcherMoved = false;
  let launcherStartX = 0;
  let launcherStartY = 0;
  let launcherOffsetX = 0;
  let launcherOffsetY = 0;

  try {
    const savedPos = JSON.parse(
      localStorage.getItem(STORAGE_LAUNCHER_POS_KEY) || "null"
    );
    if (savedPos && typeof savedPos.left === "number" && typeof savedPos.top === "number") {
      launcher.style.right = "auto";
      launcher.style.bottom = "auto";
      launcher.style.left = `${clamp(savedPos.left, 8, window.innerWidth - 68)}px`;
      launcher.style.top = `${clamp(savedPos.top, 8, window.innerHeight - 68)}px`;
    }
  } catch {
    // Ignore invalid saved launcher position
  }

  launcher.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    try {
      launcher.setPointerCapture(e.pointerId);
    } catch {}
    isLauncherDragging = true;
    launcherMoved = false;
    const rect = launcher.getBoundingClientRect();
    launcherStartX = e.clientX;
    launcherStartY = e.clientY;
    launcherOffsetX = e.clientX - rect.left;
    launcherOffsetY = e.clientY - rect.top;
  });

  function positionLauncherNearPanel() {
    if (window.innerWidth <= 480) return;
    const pRect = panel.getBoundingClientRect();
    const gap = 12;
    const size = 60;
    const nextX = clamp(pRect.right - size, 8, window.innerWidth - size - 8);
    let nextY = pRect.bottom + gap;
    if (nextY + size > window.innerHeight - 8) {
      nextY = pRect.top - size - gap;
    }
    nextY = clamp(nextY, 8, window.innerHeight - size - 8);
    launcher.style.right = "auto";
    launcher.style.bottom = "auto";
    launcher.style.left = `${nextX}px`;
    launcher.style.top = `${nextY}px`;
    localStorage.setItem(
      STORAGE_LAUNCHER_POS_KEY,
      JSON.stringify({ left: Math.round(nextX), top: Math.round(nextY) })
    );
  }

  function positionPanelNearLauncher() {
    if (window.innerWidth <= 480) return;
    const lRect = launcher.getBoundingClientRect();
    const pRect = panel.getBoundingClientRect();
    const gap = 12;

    let left = lRect.right - pRect.width;
    if (left < 8) left = lRect.left;
    left = clamp(left, 8, window.innerWidth - pRect.width - 8);

    let top = lRect.top - pRect.height - gap;
    if (top < 8) {
      top = lRect.bottom + gap;
    }
    top = clamp(top, 8, window.innerHeight - pRect.height - 8);

    panel.style.right = "auto";
    panel.style.bottom = "auto";
    panel.style.left = `${left}px`;
    panel.style.top = `${top}px`;
  }

  window.addEventListener("pointermove", (e) => {
    if (isLauncherDragging) {
      const dist = Math.hypot(e.clientX - launcherStartX, e.clientY - launcherStartY);
      if (dist > 5) {
        launcherMoved = true;
      }
      if (launcherMoved) {
        const nextX = clamp(e.clientX - launcherOffsetX, 8, window.innerWidth - 68);
        const nextY = clamp(e.clientY - launcherOffsetY, 8, window.innerHeight - 68);
        launcher.style.right = "auto";
        launcher.style.bottom = "auto";
        launcher.style.left = `${nextX}px`;
        launcher.style.top = `${nextY}px`;
        if (panel.classList.contains("open")) {
          positionPanelNearLauncher();
        }
      }
      return;
    }
    if (resizeDir) {
      const dx = e.clientX - startX;
      const dy = e.clientY - startY;
      let newW = startW;
      let newH = startH;
      let newLeft = startLeft;
      let newTop = startTop;

      if (resizeDir.includes("e")) {
        newW = clamp(startW + dx, MIN_W, window.innerWidth - startLeft - 8);
      }
      if (resizeDir.includes("s")) {
        newH = clamp(startH + dy, MIN_H, window.innerHeight - startTop - 8);
      }
      if (resizeDir.includes("w")) {
        const maxW = startLeft + startW - 8;
        newW = clamp(startW - dx, MIN_W, maxW);
        newLeft = startLeft + (startW - newW);
      }
      if (resizeDir.includes("n")) {
        const maxH = startTop + startH - 8;
        newH = clamp(startH - dy, MIN_H, maxH);
        newTop = startTop + (startH - newH);
      }

      panel.style.width = `${newW}px`;
      panel.style.height = `${newH}px`;
      panel.style.left = `${newLeft}px`;
      panel.style.top = `${newTop}px`;
    } else if (isDragging) {
      const rect = panel.getBoundingClientRect();
      const maxX = window.innerWidth - rect.width - 8;
      const maxY = window.innerHeight - rect.height - 8;
      const nextX = clamp(e.clientX - dragOffsetX, 8, maxX);
      const nextY = clamp(e.clientY - dragOffsetY, 8, maxY);
      panel.style.left = `${nextX}px`;
      panel.style.top = `${nextY}px`;
      positionLauncherNearPanel();
    }
  });

  function endPointerInteraction() {
    if (resizeDir) {
      const rect = panel.getBoundingClientRect();
      localStorage.setItem(
        STORAGE_SIZE_KEY,
        JSON.stringify({ width: Math.round(rect.width), height: Math.round(rect.height) })
      );
    }
    if (isLauncherDragging && launcherMoved) {
      const rect = launcher.getBoundingClientRect();
      localStorage.setItem(
        STORAGE_LAUNCHER_POS_KEY,
        JSON.stringify({ left: Math.round(rect.left), top: Math.round(rect.top) })
      );
    }
    resizeDir = null;
    isDragging = false;
    isLauncherDragging = false;
  }

  window.addEventListener("pointerup", endPointerInteraction);
  window.addEventListener("pointercancel", endPointerInteraction);

  window.addEventListener("resize", () => {
    if (window.innerWidth <= 480) return;
    if (launcher.style.left && launcher.style.left !== "auto") {
      const lRect = launcher.getBoundingClientRect();
      launcher.style.left = `${clamp(lRect.left, 8, window.innerWidth - 68)}px`;
      launcher.style.top = `${clamp(lRect.top, 8, window.innerHeight - 68)}px`;
    }
    if (panel.classList.contains("open") && panel.style.left && panel.style.left !== "auto") {
      const pRect = panel.getBoundingClientRect();
      panel.style.left = `${clamp(pRect.left, 8, window.innerWidth - pRect.width - 8)}px`;
      panel.style.top = `${clamp(pRect.top, 8, window.innerHeight - pRect.height - 8)}px`;
    }
  });

  chatInput.addEventListener("input", () => {
    chatInput.style.height = "auto";
    chatInput.style.height = `${Math.min(chatInput.scrollHeight, 120)}px`;
  });

  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      chatForm.requestSubmit();
    }
  });

  messagesEl.addEventListener("click", async (e) => {
    const btn = e.target.closest(".copy-code-btn");
    if (!btn) return;
    const codeEl = btn.parentElement && btn.parentElement.querySelector("pre code");
    if (!codeEl) return;
    const codeText = codeEl.textContent || "";

    try {
      await navigator.clipboard.writeText(codeText);
    } catch {
      const tmp = document.createElement("textarea");
      tmp.value = codeText;
      tmp.style.position = "fixed";
      tmp.style.opacity = "0";
      document.body.appendChild(tmp);
      tmp.select();
      document.execCommand("copy");
      tmp.remove();
    }

    btn.textContent = "Copied!";
    btn.classList.add("copied");
    setTimeout(() => {
      btn.textContent = "Copy";
      btn.classList.remove("copied");
    }, 1500);
  });

  let currentProvider = localStorage.getItem(STORAGE_PROVIDER_KEY) || "nvidia";

  function setActiveProvider(provider) {
    currentProvider = provider;
    localStorage.setItem(STORAGE_PROVIDER_KEY, provider);
    const options = modelMenu.querySelectorAll(".model-option");
    options.forEach((opt) => {
      const isMatch = opt.dataset.provider === provider;
      opt.classList.toggle("active", isMatch);
      if (isMatch) {
        modelBoxLabel.textContent = opt.textContent;
      }
    });
  }

  function closeModelMenu() {
    modelMenu.classList.remove("open");
    modelBoxBtn.setAttribute("aria-expanded", "false");
  }

  modelBoxBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const isOpen = modelMenu.classList.toggle("open");
    modelBoxBtn.setAttribute("aria-expanded", String(isOpen));
  });

  modelMenu.addEventListener("click", (e) => {
    const opt = e.target.closest(".model-option");
    if (!opt || opt.disabled) return;
    setActiveProvider(opt.dataset.provider);
    closeModelMenu();
  });

  document.addEventListener("click", (e) => {
    if (!e.composedPath().includes(modelPicker)) {
      closeModelMenu();
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && modelMenu.classList.contains("open")) {
      closeModelMenu();
      modelBoxBtn.focus();
    }
  });

  setActiveProvider(currentProvider);

  async function loadAvailableModels() {
    try {
      const res = await fetch(`${API_BASE}/models`);
      if (!res.ok) return;
      const data = await res.json();
      if (!Array.isArray(data.providers)) return;

      modelMenu.innerHTML = "";
      data.providers.forEach((p) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "model-option";
        btn.dataset.provider = p.provider;
        btn.textContent = p.configured
          ? p.label
          : p.provider === "ollama"
            ? `${p.label} (offline)`
            : p.provider === "qwen" || p.provider === "deepseek"
              ? `${p.label} (not pulled/no key)`
              : `${p.label} (no key)`;
        btn.disabled = !p.configured;
        modelMenu.appendChild(btn);
      });

      const storedProvider = localStorage.getItem(STORAGE_PROVIDER_KEY);
      const isConfigured = (id) =>
        Boolean(id && data.providers.some((p) => p.provider === id && p.configured));

      const preferred =
        (isConfigured(storedProvider) && storedProvider) ||
        (isConfigured(data.default_provider) && data.default_provider) ||
        data.providers.find((p) => p.configured)?.provider ||
        data.default_provider ||
        data.providers[0]?.provider;
      if (preferred) {
        setActiveProvider(preferred);
      }
    } catch {
      // Keep default fallback options if /models is unreachable on load.
    }
  }

  function appendMessage(role, text = "") {
    const div = document.createElement("div");
    div.className = `msg ${role}`;
    div.innerHTML = text ? formatMessage(text) : "...";
    messagesEl.appendChild(div);
    messagesEl.scrollTop = messagesEl.scrollHeight;
    return div;
  }

  function togglePanel(forceOpen) {
    const shouldOpen =
      typeof forceOpen === "boolean"
        ? forceOpen
        : !panel.classList.contains("open");
    panel.classList.toggle("open", shouldOpen);
    if (shouldOpen) {
      positionPanelNearLauncher();
      chatInput.focus();
      if (!sessionId || !sessionId.includes(".")) {
        ensureSessionId()
          .then((id) => {
            sessionId = id;
          })
          .catch(() => {
            // Ignore background prefetch errors; submit will retry.
          });
      }
    }
  }

  launcher.addEventListener("click", () => {
    if (launcherMoved) {
      launcherMoved = false;
      return;
    }
    togglePanel();
  });
  closeBtn.addEventListener("click", () => togglePanel(false));

  newChatBtn.addEventListener("click", async () => {
    if (isStreaming) return;
    try {
      sessionId = await ensureSessionId(true);
    } catch {
      sessionId = null;
    }
    messagesEl.innerHTML = "";
    appendMessage(
      "bot",
      "Started a fresh conversation. Ask me anything about the coding club!"
    );
  });

  chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const message = chatInput.value.trim();
    if (!message || isStreaming) return;

    chatInput.value = "";
    chatInput.style.height = "auto";
    appendMessage("user", message);
    const botBubble = appendMessage("bot", "");

    isStreaming = true;
    sendBtn.disabled = true;
    let accumulated = "";

    try {
      if (!sessionId || !sessionId.includes(".")) {
        sessionId = await ensureSessionId(false);
      }

      let response = await fetch(`${API_BASE}/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message,
          session_id: sessionId,
          provider: currentProvider,
        }),
      });

      if (response.status === 403) {
        sessionId = await ensureSessionId(true);
        response = await fetch(`${API_BASE}/chat/stream`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            message,
            session_id: sessionId,
            provider: currentProvider,
          }),
        });
      }

      if (!response.ok || !response.body) {
        const errText = await response.text();
        throw new Error(errText || `HTTP ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let rafId = null;
      let renderPending = false;

      const renderBotBubble = () => {
        rafId = null;
        renderPending = false;
        botBubble.innerHTML = formatMessage(accumulated || "...");
        messagesEl.scrollTop = messagesEl.scrollHeight;
      };

      const scheduleRender = () => {
        if (renderPending) return;
        renderPending = true;
        rafId = requestAnimationFrame(renderBotBubble);
      };

      const processEvent = (evt) => {
        const dataLines = evt
          .split("\n")
          .filter((l) => l.startsWith("data:"))
          .map((l) => (l.startsWith("data: ") ? l.slice(6) : l.slice(5)));
        if (dataLines.length === 0) return;

        const dataStr = dataLines.join("\n").trim();
        if (!dataStr || dataStr === "[DONE]") return;

        try {
          const parsed = JSON.parse(dataStr);
          if (parsed.warning) {
            botBubble.classList.add("warning");
          }
          if (parsed.error) {
            accumulated += `\n[Error: ${parsed.error}]`;
          } else if (parsed.token) {
            accumulated += parsed.token;
          }
          scheduleRender();
        } catch {
          // Ignore malformed SSE chunks.
        }
      };

      try {
        while (true) {
          const { value, done } = await reader.read();
          if (done) {
            buffer += decoder.decode();
          } else {
            buffer += decoder.decode(value, { stream: true });
          }

          buffer = buffer.replace(/\r\n/g, "\n");
          const events = buffer.split("\n\n");
          buffer = done ? "" : (events.pop() || "");

          for (const evt of events) {
            if (evt.trim()) {
              processEvent(evt);
            }
          }

          if (done) break;
        }
      } finally {
        if (rafId !== null) {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
      }

      if (renderPending || accumulated) {
        renderBotBubble();
      } else {
        botBubble.innerHTML = formatMessage("No response received.");
      }
    } catch (err) {
      botBubble.innerHTML = formatMessage(
        `Could not reach assistant: ${err.message}`
      );
    } finally {
      isStreaming = false;
      sendBtn.disabled = false;
      chatInput.focus();
    }
  });

  loadAvailableModels();
})();
