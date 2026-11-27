import { JobSSEClient } from "./sse.js";
import { SplatViewer } from "./viewer.js";

const STAGE_ORDER = ["extract_frames", "sfm_colmap", "train_3dgs", "export_splat"];

const state = {
  system: null,
  jobs: [],
  selectedJobId: null,
  selectedFiles: [],
  preset: "balanced",
  strategy: "default",
  sse: null,
  loadedViewerJobId: null,
};

// DOM refs
const els = {
  sysBadge: document.getElementById("sys-badge"),
  sysBadgeText: document.getElementById("sys-badge-text"),
  sysDrawer: document.getElementById("sys-drawer"),
  sysDrawerClose: document.getElementById("sys-drawer-close"),
  sysChecks: document.getElementById("sys-checks"),
  sysWarnings: document.getElementById("sys-warnings"),

  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("file-input"),
  fileSummary: document.getElementById("file-summary"),
  jobName: document.getElementById("job-name"),
  presetGroup: document.getElementById("preset-group"),
  strategyGroup: document.getElementById("strategy-group"),
  uploadForm: document.getElementById("upload-form"),
  uploadError: document.getElementById("upload-error"),
  submitBtn: document.getElementById("submit-btn"),

  jobsList: document.getElementById("jobs-list"),
  jobsCount: document.getElementById("jobs-count"),

  viewEmpty: document.getElementById("view-empty"),
  viewMonitor: document.getElementById("view-monitor"),
  viewViewer: document.getElementById("view-viewer"),

  monTitle: document.getElementById("mon-title"),
  monStatusBadge: document.getElementById("mon-status-badge"),
  monSubtitle: document.getElementById("mon-subtitle"),
  monCancelBtn: document.getElementById("mon-cancel-btn"),
  monDeleteBtn: document.getElementById("mon-delete-btn"),
  stepper: document.getElementById("stepper"),
  monProgressBar: document.getElementById("mon-progress-bar"),
  monProgressPct: document.getElementById("mon-progress-pct"),
  monErrorBox: document.getElementById("mon-error-box"),
  mStep: document.getElementById("m-step"),
  mLoss: document.getElementById("m-loss"),
  mGs: document.getElementById("m-gs"),
  mVram: document.getElementById("m-vram"),
  monLogs: document.getElementById("mon-logs"),

  splatCanvas: document.getElementById("splat-canvas"),
  viewerLoading: document.getElementById("viewer-loading"),
  viewerLoadingText: document.getElementById("viewer-loading-text"),
  viewerJobName: document.getElementById("viewer-job-name"),
  viewerJobMeta: document.getElementById("viewer-job-meta"),
  btnResetView: document.getElementById("btn-reset-view"),
  btnDlSplat: document.getElementById("btn-dl-splat"),
  btnDlPly: document.getElementById("btn-dl-ply"),
  btnToggleLogs: document.getElementById("btn-toggle-logs"),
  viewerLogsModal: document.getElementById("viewer-logs-modal"),
  viewerLogsClose: document.getElementById("viewer-logs-close"),
  viewerLogsPre: document.getElementById("viewer-logs-pre"),
};

const viewer = new SplatViewer(els.splatCanvas, {
  onLoading: (show, msg) => {
    els.viewerLoading.classList.toggle("hidden", !show);
    if (msg) els.viewerLoadingText.textContent = msg;
  },
});

// ---- System Health ----
async function loadSystemInfo() {
  try {
    const res = await fetch("/api/system");
    const info = await res.json();
    state.system = info;
    renderSystemInfo(info);
  } catch (err) {
    els.sysBadge.className = "sys-badge not-ready";
    els.sysBadgeText.textContent = "Server Offline";
  }
}

function renderSystemInfo(info) {
  const vramGb = info.vram_total_mb ? `${(info.vram_total_mb / 1024).toFixed(0)} GB VRAM` : "";
  if (info.mock_gpu) {
    els.sysBadge.className = "sys-badge mock";
    els.sysBadgeText.textContent = `Mock GPU • ${info.gpu_name}`;
  } else if (info.ready) {
    els.sysBadge.className = "sys-badge ready";
    els.sysBadgeText.textContent = [info.gpu_name, vramGb, "Ready"].filter(Boolean).join(" • ");
  } else {
    els.sysBadge.className = "sys-badge not-ready";
    els.sysBadgeText.textContent = `${info.gpu_name || "Setup Needed"} • Action Required`;
  }

  const p = info.packages || {};
  const checks = [
    ["Python " + (info.python_version || ""), true],
    ["PyTorch", p.torch],
    ["CUDA", p.cuda_available],
    ["gsplat", p.gsplat],
    ["pycolmap", p.pycolmap],
    ["OpenCV", p.opencv],
    ["plyfile", p.plyfile],
    ["Trainer", p.trainer_present],
    ["Viewer", p.viewer_present],
  ];
  els.sysChecks.innerHTML = checks
    .map(([label, ok]) => `<span class="check-pill ${ok ? "ok" : "bad"}">${ok ? "✓" : "✕"} ${escapeHtml(label)}</span>`)
    .join("");

  els.sysWarnings.innerHTML = (info.warnings || [])
    .map((w) => `<div>• ${escapeHtml(w)}</div>`)
    .join("");
}

// ---- Jobs List & Selection ----
async function loadJobs() {
  const res = await fetch("/api/jobs");
  state.jobs = await res.json();
  renderJobsList();
  if (!state.selectedJobId && state.jobs.length > 0) {
    selectJob(state.jobs[0].id);
  }
}

function upsertJob(job) {
  const idx = state.jobs.findIndex((j) => j.id === job.id);
  if (idx >= 0) {
    state.jobs[idx] = job;
  } else {
    state.jobs.unshift(job);
  }
  renderJobsList();
  if (state.selectedJobId === job.id) {
    renderSelectedJob(job);
  }
}

function renderJobsList() {
  els.jobsCount.textContent = String(state.jobs.length);
  if (state.jobs.length === 0) {
    els.jobsList.innerHTML = `<div class="empty-list">No jobs yet. Upload a video or photo set to begin.</div>`;
    return;
  }

  els.jobsList.innerHTML = state.jobs
    .map((j) => {
      const selected = j.id === state.selectedJobId ? "selected" : "";
      const gsText = j.metrics?.num_gaussians
        ? `${j.metrics.num_gaussians.toLocaleString()} splats`
        : `${j.preset} • ${j.input_type}`;
      return `
        <div class="job-item ${selected}" data-id="${escapeHtml(j.id)}">
          <div class="job-item-main">
            <div class="job-item-name">${escapeHtml(j.name)}</div>
            <div class="job-item-sub">${escapeHtml(gsText)}</div>
          </div>
          <span class="badge ${escapeHtml(j.status)}">${escapeHtml(j.status)}</span>
        </div>
      `;
    })
    .join("");
}

async function selectJob(jobId) {
  if (state.sse) {
    state.sse.close();
    state.sse = null;
  }
  state.selectedJobId = jobId;
  renderJobsList();

  const job = state.jobs.find((j) => j.id === jobId);
  if (!job) {
    showPanel("empty");
    return;
  }

  els.monLogs.textContent = "";
  renderSelectedJob(job);

  // Load existing log history
  try {
    const logRes = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/logs`);
    if (logRes.ok) {
      const txt = await logRes.text();
      els.monLogs.textContent = txt;
      els.monLogs.scrollTop = els.monLogs.scrollHeight;
    }
  } catch {
    // ignore
  }

  // Subscribe to live SSE updates while active
  if (job.status === "queued" || job.status === "running") {
    state.sse = new JobSSEClient(jobId, {
      onSnapshot: (j) => upsertJob(j),
      onProgress: (j) => upsertJob(j),
      onStatus: (j) => {
        upsertJob(j);
        if (j.status !== "queued" && j.status !== "running" && state.sse) {
          state.sse.close();
          state.sse = null;
        }
      },
      onLog: ({ line }) => {
        if (!line) return;
        els.monLogs.textContent += (els.monLogs.textContent ? "\n" : "") + line;
        els.monLogs.scrollTop = els.monLogs.scrollHeight;
      },
    });
  }
}

function showPanel(mode) {
  els.viewEmpty.classList.toggle("hidden", mode !== "empty");
  els.viewMonitor.classList.toggle("hidden", mode !== "monitor");
  els.viewViewer.classList.toggle("hidden", mode !== "viewer");
  if (mode !== "viewer" && state.loadedViewerJobId) {
    viewer.dispose();
    state.loadedViewerJobId = null;
  }
}

function renderSelectedJob(job) {
  if (job.status === "completed") {
    showPanel("viewer");
    els.viewerJobName.textContent = job.name;
    const splatMb = job.outputs?.splat_bytes
      ? `${(job.outputs.splat_bytes / (1024 * 1024)).toFixed(2)} MB`
      : "";
    const gs = job.metrics?.num_gaussians
      ? `${job.metrics.num_gaussians.toLocaleString()} Gaussians`
      : "";
    els.viewerJobMeta.textContent = [gs, splatMb, job.preset].filter(Boolean).join(" • ");

    const splatUrl = `/api/jobs/${encodeURIComponent(job.id)}/output/scene.splat`;
    const plyUrl = `/api/jobs/${encodeURIComponent(job.id)}/output/scene.ply`;
    els.btnDlSplat.href = splatUrl;
    els.btnDlPly.href = plyUrl;

    if (state.loadedViewerJobId !== job.id) {
      state.loadedViewerJobId = job.id;
      viewer.load(splatUrl).catch((err) => {
        console.error("Viewer load failed:", err);
        els.viewerLoading.classList.remove("hidden");
        els.viewerLoadingText.textContent = `Viewer error: ${err.message}`;
      });
    }
    return;
  }

  // Queued / Running / Failed / Cancelled -> Monitor view
  showPanel("monitor");
  els.monTitle.textContent = job.name;
  els.monStatusBadge.className = `badge ${job.status}`;
  els.monStatusBadge.textContent = job.status;
  els.monSubtitle.textContent =
    `${job.preset} preset • ${job.strategy} strategy • ${job.input_type} • ${job.id}`;

  const isActive = job.status === "queued" || job.status === "running";
  els.monCancelBtn.classList.toggle("hidden", !isActive);

  // Stepper
  const curIdx = STAGE_ORDER.indexOf(job.stage);
  for (const el of els.stepper.querySelectorAll(".step")) {
    const st = el.dataset.stage;
    const idx = STAGE_ORDER.indexOf(st);
    el.classList.remove("active", "done");
    if (curIdx > idx || job.stage === "done") {
      el.classList.add("done");
    } else if (curIdx === idx && job.status === "running") {
      el.classList.add("active");
    }
  }

  const pct = Math.round((job.progress || 0) * 100);
  els.monProgressBar.style.width = `${pct}%`;
  els.monProgressPct.textContent = `${pct}%`;

  // Error banner
  if (job.error) {
    els.monErrorBox.textContent = job.error;
    els.monErrorBox.classList.remove("hidden");
  } else {
    els.monErrorBox.classList.add("hidden");
  }

  // Metrics
  const m = job.metrics || {};
  els.mStep.textContent = m.total_steps ? `${(m.step || 0).toLocaleString()} / ${m.total_steps.toLocaleString()}` : "—";
  els.mLoss.textContent = m.loss != null ? Number(m.loss).toFixed(4) : "—";
  els.mGs.textContent = m.num_gaussians ? m.num_gaussians.toLocaleString() : "—";
  els.mVram.textContent = m.vram_mb ? `${(m.vram_mb / 1024).toFixed(1)} GB` : "—";
}

// ---- Upload & Controls ----
function setSelectedFiles(fileList) {
  state.selectedFiles = Array.from(fileList || []);
  els.uploadError.classList.add("hidden");
  if (state.selectedFiles.length === 0) {
    els.fileSummary.classList.add("hidden");
    els.submitBtn.disabled = true;
    return;
  }
  const totalMb = state.selectedFiles.reduce((acc, f) => acc + f.size, 0) / (1024 * 1024);
  const label =
    state.selectedFiles.length === 1
      ? `${state.selectedFiles[0].name} (${totalMb.toFixed(1)} MB)`
      : `${state.selectedFiles.length} files (${totalMb.toFixed(1)} MB)`;
  els.fileSummary.textContent = label;
  els.fileSummary.classList.remove("hidden");
  els.submitBtn.disabled = false;
}

els.dropzone.addEventListener("click", () => els.fileInput.click());
els.dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropzone.classList.add("dragover");
});
els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("dragover"));
els.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropzone.classList.remove("dragover");
  setSelectedFiles(e.dataTransfer.files);
});
els.fileInput.addEventListener("change", () => setSelectedFiles(els.fileInput.files));

els.presetGroup.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-preset]");
  if (!btn) return;
  state.preset = btn.dataset.preset;
  for (const p of els.presetGroup.querySelectorAll(".pill")) {
    p.classList.toggle("active", p === btn);
  }
});

els.strategyGroup.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-strategy]");
  if (!btn) return;
  state.strategy = btn.dataset.strategy;
  for (const s of els.strategyGroup.querySelectorAll(".seg")) {
    s.classList.toggle("active", s === btn);
  }
});

els.uploadForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (state.selectedFiles.length === 0) return;

  els.uploadError.classList.add("hidden");
  els.submitBtn.disabled = true;
  els.submitBtn.textContent = "Uploading...";

  try {
    const fd = new FormData();
    fd.append("name", els.jobName.value.trim());
    fd.append("preset", state.preset);
    fd.append("strategy", state.strategy);
    for (const file of state.selectedFiles) {
      fd.append("files", file, file.name);
    }

    const res = await fetch("/api/jobs", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `Upload failed (${res.status})`);
    }

    // Reset form
    els.jobName.value = "";
    els.fileInput.value = "";
    setSelectedFiles([]);

    upsertJob(data);
    selectJob(data.id);
  } catch (err) {
    els.uploadError.textContent = err.message;
    els.uploadError.classList.remove("hidden");
  } finally {
    els.submitBtn.textContent = "Generate Splat";
    els.submitBtn.disabled = state.selectedFiles.length === 0;
  }
});

els.jobsList.addEventListener("click", (e) => {
  const item = e.target.closest(".job-item");
  if (!item) return;
  selectJob(item.dataset.id);
});

els.monCancelBtn.addEventListener("click", async () => {
  if (!state.selectedJobId) return;
  const res = await fetch(`/api/jobs/${encodeURIComponent(state.selectedJobId)}/cancel`, {
    method: "POST",
  });
  if (res.ok) {
    upsertJob(await res.json());
  }
});

els.monDeleteBtn.addEventListener("click", async () => {
  if (!state.selectedJobId) return;
  const id = state.selectedJobId;
  const res = await fetch(`/api/jobs/${encodeURIComponent(id)}`, { method: "DELETE" });
  if (res.ok) {
    if (state.sse) {
      state.sse.close();
      state.sse = null;
    }
    state.jobs = state.jobs.filter((j) => j.id !== id);
    state.selectedJobId = null;
    renderJobsList();
    if (state.jobs.length > 0) {
      selectJob(state.jobs[0].id);
    } else {
      showPanel("empty");
    }
  }
});

// Viewer toolbar & drawer controls
els.sysBadge.addEventListener("click", () => els.sysDrawer.classList.toggle("hidden"));
els.sysDrawerClose.addEventListener("click", () => els.sysDrawer.classList.add("hidden"));
els.btnResetView.addEventListener("click", () => viewer.resetView());
els.btnToggleLogs.addEventListener("click", async () => {
  els.viewerLogsModal.classList.toggle("hidden");
  if (!els.viewerLogsModal.classList.contains("hidden") && state.selectedJobId) {
    const res = await fetch(`/api/jobs/${encodeURIComponent(state.selectedJobId)}/logs`);
    els.viewerLogsPre.textContent = res.ok ? await res.text() : "No logs.";
  }
});
els.viewerLogsClose.addEventListener("click", () => els.viewerLogsModal.classList.add("hidden"));

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Boot
loadSystemInfo();
loadJobs();
