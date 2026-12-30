const filters = document.querySelector("#historyFilters");
const stateChip = document.querySelector("#historyState");
const errorLine = document.querySelector("#historyError");
const labelFilter = document.querySelector("#labelFilter");
const zoneFilter = document.querySelector("#zoneFilter");
const cameraFilter = document.querySelector("#cameraFilter");
const cameraFilterField = document.querySelector("#cameraFilterField");
const cameraColumnHead = document.querySelector("#cameraColumnHead");
const rangeButtons = Array.from(document.querySelectorAll("[data-range]"));
const rows = document.querySelector("#historyRows");
const emptyHint = document.querySelector("#historyEmpty");
const summaryTotal = document.querySelector("#summaryTotal");
const summaryTopLabel = document.querySelector("#summaryTopLabel");
const summaryAvgDwell = document.querySelector("#summaryAvgDwell");
const quickBar = document.querySelector("#historyQuickBar");
const quickLabels = document.querySelector("#historyQuickLabels");
const exportCsvButton = document.querySelector("#exportCsvButton");

const state = { rangeSec: 3600, cameras: {}, multiCamera: false, lastEvents: [] };

function setChip(text, tone) {
  stateChip.textContent = text;
  stateChip.classList.remove("good", "warn", "bad");
  stateChip.classList.add(tone);
}

function showError(message) {
  errorLine.hidden = !message;
  errorLine.textContent = message || "";
}

function renderRange() {
  for (const button of rangeButtons) {
    const active = Number(button.dataset.range) === state.rangeSec;
    button.setAttribute("aria-pressed", active ? "true" : "false");
    button.classList.toggle("is-active", active);
  }
}

function formatTime(epochSec) {
  if (!epochSec) {
    return "—";
  }
  return new Date(epochSec * 1000).toLocaleString();
}

function buildQuery() {
  const params = new URLSearchParams({ limit: "500" });
  if (state.rangeSec > 0) {
    params.set("since", String(Math.floor(Date.now() / 1000 - state.rangeSec)));
  }
  const label = labelFilter.value.trim();
  const zone = zoneFilter.value.trim();
  if (label) {
    params.set("label", label);
  }
  if (zone) {
    params.set("zone", zone);
  }
  const camera = cameraFilter?.value.trim();
  if (camera) {
    params.set("camera_id", camera);
  }
  return params.toString();
}

async function loadCameras() {
  try {
    const response = await fetch("/api/cameras", { cache: "no-store" });
    if (!response.ok) {
      return;
    }
    const payload = await response.json();
    state.multiCamera = payload.multi_camera === true;
    state.cameras = Object.fromEntries(
      (payload.cameras || []).map((camera) => [camera.camera_id, camera.display_name]),
    );
  } catch {
    // Single-camera fallback: leave the filter hidden.
  }
  renderCameraFilter();
}

function renderCameraFilter() {
  if (cameraColumnHead) {
    cameraColumnHead.hidden = !state.multiCamera;
  }
  if (!cameraFilter || !cameraFilterField) {
    return;
  }
  cameraFilterField.hidden = !state.multiCamera;
  if (!state.multiCamera) {
    return;
  }
  const current = cameraFilter.value;
  cameraFilter.textContent = "";
  cameraFilter.append(new Option("全部相機", ""));
  for (const [id, name] of Object.entries(state.cameras)) {
    cameraFilter.append(new Option(name === id ? id : `${name} (${id})`, id));
  }
  cameraFilter.value = current;
}

function cameraLabel(id) {
  if (!id) {
    return "—";
  }
  return state.cameras[id] || id;
}

function renderSummaryAndChips(events) {
  if (summaryTotal) {
    summaryTotal.textContent = String(events.length);
  }
  const labelCounts = new Map();
  let totalDwell = 0;
  for (const event of events) {
    const label = event.label || "";
    if (label) {
      labelCounts.set(label, (labelCounts.get(label) || 0) + 1);
    }
    totalDwell += Number(event.dwell_sec ?? 0);
  }
  const sortedLabels = Array.from(labelCounts.entries()).sort((a, b) => b[1] - a[1]);
  if (summaryTopLabel) {
    summaryTopLabel.textContent =
      sortedLabels.length > 0 ? `${sortedLabels[0][0]} (${sortedLabels[0][1]})` : "—";
  }
  if (summaryAvgDwell) {
    summaryAvgDwell.textContent =
      events.length > 0 ? (totalDwell / events.length).toFixed(1) : "0.0";
  }
  if (exportCsvButton) {
    exportCsvButton.disabled = events.length === 0;
  }
  if (quickBar && quickLabels) {
    quickLabels.textContent = "";
    const topLabels = sortedLabels.slice(0, 8);
    quickBar.hidden = topLabels.length === 0;
    const activeLabel = labelFilter.value.trim();
    for (const [label, count] of topLabels) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "compact-button";
      btn.classList.toggle("is-active", activeLabel === label);
      btn.textContent = `${label} · ${count}`;
      btn.addEventListener("click", () => {
        labelFilter.value = labelFilter.value.trim() === label ? "" : label;
        void loadHistory();
      });
      quickLabels.append(btn);
    }
  }
}

function renderRows(events) {
  rows.textContent = "";
  emptyHint.hidden = events.length > 0;
  for (const event of events) {
    const tr = document.createElement("tr");
    appendCell(tr, formatTime(event.first_seen));
    if (state.multiCamera) {
      appendCell(tr, cameraLabel(event.camera_id));
    }
    appendCell(tr, event.label || "—");
    appendCell(tr, event.track_id != null ? `#${event.track_id}` : "—");
    appendCell(tr, (event.zones || []).join(", ") || "—");
    appendCell(tr, String(event.dwell_sec ?? 0));
    appendCell(tr, `${Math.round((event.max_confidence ?? 0) * 100)}%`);
    appendCell(tr, String(event.frames ?? 0));
    rows.append(tr);
  }
}

function appendCell(tr, text) {
  const td = document.createElement("td");
  td.textContent = text;
  tr.append(td);
}

function exportCsv() {
  if (!state.lastEvents.length) {
    return;
  }
  const escape = (val) => `"${String(val ?? "").replace(/"/g, '""')}"`;
  const headers = ["first_seen", "camera_id", "label", "track_id", "zones", "dwell_sec", "max_confidence", "frames"];
  const lines = [headers.join(",")];
  for (const ev of state.lastEvents) {
    lines.push(
      [
        formatTime(ev.first_seen),
        cameraLabel(ev.camera_id),
        ev.label || "",
        ev.track_id ?? "",
        (ev.zones || []).join("; "),
        ev.dwell_sec ?? 0,
        ev.max_confidence ?? 0,
        ev.frames ?? 0,
      ]
        .map(escape)
        .join(","),
    );
  }
  const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `yolo-elf-history-${Date.now()}.csv`;
  link.click();
  URL.revokeObjectURL(url);
}

async function loadHistory() {
  setChip("查詢中…", "warn");
  showError("");
  try {
    const response = await fetch(`/api/events?${buildQuery()}`, { cache: "no-store" });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const payload = await response.json();
    const events = payload.events || [];
    state.lastEvents = events;
    renderRows(events);
    renderSummaryAndChips(events);
    setChip(`${payload.count ?? events.length} 筆`, "good");
  } catch {
    setChip("讀取失敗", "bad");
    showError("無法讀取偵測歷史，請確認伺服器正在執行且已啟用事件記錄。");
  }
}

for (const button of rangeButtons) {
  button.addEventListener("click", () => {
    state.rangeSec = Number(button.dataset.range);
    renderRange();
    loadHistory();
  });
}

filters.addEventListener("submit", (event) => {
  event.preventDefault();
  loadHistory();
});

cameraFilter?.addEventListener("change", loadHistory);
exportCsvButton?.addEventListener("click", exportCsv);

renderRange();
void loadCameras().then(loadHistory);
