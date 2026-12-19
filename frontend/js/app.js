/**
 * #03 街区人员倒地/晕倒识别系统 — 前后端分离前端逻辑
 * 支持：明暗主题切换、手机端 Tab 适配、SQLite 实时统计、10 秒持续倒地监测、本地 VLM 辅助开关
 */

const API_BASE = window.API_BASE || '';

let currentFile = null;
let currentSamplePath = null;
let monitorInterval = null;

/* ==================== 明暗主题切换 ==================== */
function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  localStorage.setItem('fall_ui_theme', theme);
  const btn = document.getElementById('themeToggleBtn');
  if (btn) {
    btn.textContent = theme === 'light' ? '🌙 切换深色' : '☀️ 切换浅色';
  }
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute('data-theme') || 'dark';
  applyTheme(cur === 'dark' ? 'light' : 'dark');
}

/* ==================== 手机端 Tab 切换 ==================== */
function switchMobileTab(tabId) {
  const panels = {
    controls: document.getElementById('panelControls'),
    viewer: document.getElementById('panelViewer'),
    alerts: document.getElementById('panelAlerts'),
  };
  Object.entries(panels).forEach(([k, el]) => {
    if (!el) return;
    el.classList.toggle('mobile-hidden', k !== tabId);
  });
  document.querySelectorAll('.mobile-tabs button').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.tab === tabId);
  });
}

function getCameraLocation() {
  const custom = document.getElementById('cameraCustom').value.trim();
  return custom || document.getElementById('cameraSelect').value || '江岸区步行街点位';
}

/* ==================== 初始化加载 ==================== */
async function init() {
  const savedTheme = localStorage.getItem('fall_ui_theme') || 'dark';
  applyTheme(savedTheme);

  const res = await fetch(`${API_BASE}/api/info`);
  const data = await res.json();

  const sel = document.getElementById('cameraSelect');
  sel.innerHTML = '';
  (data.cameras || []).forEach((c) => {
    const opt = document.createElement('option');
    opt.value = c.name || c;
    opt.textContent = c.name || c;
    sel.appendChild(opt);
  });

  const list = document.getElementById('sampleList');
  list.innerHTML = '';
  (data.samples || []).forEach((s) => {
    const btn = document.createElement('button');
    btn.className = 'sample-btn';
    btn.textContent = s.label;
    btn.onclick = () => {
      currentFile = null;
      currentSamplePath = s.path;
      document.getElementById('fileLabel').textContent = '当前样本：' + s.label;
      if (window.innerWidth <= 768) switchMobileTab('viewer');
      runSingleDetect(true);
    };
    list.appendChild(btn);
  });

  if (data.eval_summary && data.eval_summary.total_images) {
    document.getElementById('mRecall').textContent = data.eval_summary.fall_recall + '%';
    document.getElementById('mSitFp').textContent = data.eval_summary.sit_squat_fp_rate + '%';
    document.getElementById('mMs').textContent = data.eval_summary.avg_inference_ms + ' ms';
    document.getElementById('mLat').textContent = '~' + data.eval_summary.estimated_alert_latency_sec + ' s';
  }

  updateDbStats(data.db_stats);
  renderAlerts(data.alerts || []);

  if (window.innerWidth <= 768) {
    switchMobileTab('controls');
  }
}

function updateDbStats(stats) {
  if (!stats) return;
  const el = document.getElementById('mDbCount');
  if (el) el.textContent = `${stats.total_alerts} / ${stats.total_detections}`;
  const badge = document.getElementById('dbBadge');
  if (badge) {
    badge.textContent = `SQLite (${stats.db_file}) · 累计检测 ${stats.total_detections} 次 · 提示 ${stats.total_alerts} 条（待复核 ${stats.pending_alerts} / 已派员 ${stats.confirmed_alerts}）`;
  }
}

/* ==================== 图片上传与拖拽 ==================== */
document.getElementById('fileInput').addEventListener('change', (e) => {
  if (e.target.files && e.target.files[0]) {
    currentFile = e.target.files[0];
    currentSamplePath = null;
    document.getElementById('fileLabel').textContent = '已选本地图：' + currentFile.name;
    if (window.innerWidth <= 768) switchMobileTab('viewer');
    runSingleDetect(true);
  }
});

const dz = document.getElementById('dropzone');
dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.style.borderColor = 'var(--blue)'; });
dz.addEventListener('dragleave', () => { dz.style.borderColor = 'var(--border)'; });
dz.addEventListener('drop', (e) => {
  e.preventDefault();
  dz.style.borderColor = 'var(--border)';
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    currentFile = e.dataTransfer.files[0];
    currentSamplePath = null;
    document.getElementById('fileLabel').textContent = '已拖入本地图：' + currentFile.name;
    if (window.innerWidth <= 768) switchMobileTab('viewer');
    runSingleDetect(true);
  }
});

/* ==================== 核心检测接口调用 ==================== */
async function callDetect({ stepSec = 1.0, overrideDuration = null, createAlert = true }) {
  if (!currentFile && !currentSamplePath) {
    alert('请先上传一张图片或点击内置示例图');
    return null;
  }
  const fd = new FormData();
  if (currentFile) fd.append('file', currentFile);
  else fd.append('sample_path', currentSamplePath);
  fd.append('camera_location', getCameraLocation());
  fd.append('threshold_sec', document.getElementById('thresholdSec').value || '10');
  fd.append('step_sec', String(stepSec));
  if (overrideDuration !== null) fd.append('override_duration_sec', String(overrideDuration));
  fd.append('create_alert_if_triggered', String(createAlert));
  fd.append('use_local_vlm', String(document.getElementById('useLocalVlm').checked));
  fd.append('vlm_base_url', document.getElementById('vlmBaseUrl').value.trim());
  fd.append('vlm_model', document.getElementById('vlmModel').value.trim());

  const res = await fetch(`${API_BASE}/api/detect`, { method: 'POST', body: fd });
  const data = await res.json();
  if (!res.ok) {
    alert(data.detail || '检测失败');
    return null;
  }
  renderResult(data);
  if (data.db_stats) updateDbStats(data.db_stats);
  return data;
}

async function runSingleDetect(simulateOverThreshold) {
  const th = parseFloat(document.getElementById('thresholdSec').value || '10');
  const overrideDur = simulateOverThreshold ? th + 0.5 : null;
  await callDetect({ stepSec: 1.0, overrideDuration: overrideDur, createAlert: true });
}

async function toggleRealtimeMonitor() {
  const btn = document.getElementById('btnRealtime');
  if (monitorInterval) {
    clearInterval(monitorInterval);
    monitorInterval = null;
    btn.textContent = '启动 10 秒实时持续监测';
    return;
  }
  if (!currentFile && !currentSamplePath) {
    alert('请先选择或上传一张图片，再启动 10 秒实时持续监测');
    return;
  }
  if (window.innerWidth <= 768) switchMobileTab('viewer');
  await resetTimer();
  btn.textContent = '停止实时监测（计时中...）';
  let alertedInSession = false;
  monitorInterval = setInterval(async () => {
    const data = await callDetect({ stepSec: 1.0, overrideDuration: null, createAlert: !alertedInSession });
    if (!data) return;
    if (data.alert_triggered && !alertedInSession) {
      alertedInSession = true;
      clearInterval(monitorInterval);
      monitorInterval = null;
      btn.textContent = '启动 10 秒实时持续监测';
    }
  }, 1000);
}

async function resetTimer() {
  const fd = new FormData();
  fd.append('camera_location', getCameraLocation());
  await fetch(`${API_BASE}/api/reset_timer`, { method: 'POST', body: fd });
  const th = parseFloat(document.getElementById('thresholdSec').value || '10');
  document.getElementById('timerVal').textContent = `0.0s / ${th.toFixed(1)}s`;
  document.getElementById('timerFill').style.width = '0%';
  document.getElementById('timerFill').classList.remove('triggered');
  document.getElementById('timerStatus').textContent = '计时器已重置';
}

/* ==================== 渲染结果与告警记录 ==================== */
function renderResult(data) {
  document.getElementById('viewer').innerHTML = `<img src="${data.annotated_image}" alt="检测结果" />`;

  const pct = Math.min(100, (data.duration_sec / Math.max(1, data.threshold_sec)) * 100);
  const fill = document.getElementById('timerFill');
  fill.style.width = pct + '%';
  fill.classList.toggle('triggered', data.alert_triggered);
  document.getElementById('timerVal').textContent = `${data.duration_sec.toFixed(1)}s / ${data.threshold_sec.toFixed(1)}s`;

  const st = document.getElementById('timerStatus');
  const vlmNote = (data.vlm_summary && data.vlm_summary.enabled)
    ? ` ｜ <span style="color:var(--blue);">VLM: ${data.vlm_summary.status_text}</span>`
    : '';
  if (data.alert_triggered) {
    st.innerHTML = `<span style="color:var(--red);font-weight:700;">已触发疑似倒地提示（推理 ${data.analysis.inference_ms}ms），请人工复核！</span>${vlmNote}`;
  } else if (data.analysis.has_fall) {
    st.innerHTML = `<span style="color:var(--amber);">检测到疑似倒地，持续计时中...（推理 ${data.analysis.inference_ms}ms）</span>${vlmNote}`;
  } else {
    st.innerHTML = `<span style="color:var(--green);">画面正常（无倒地），推理耗时 ${data.analysis.inference_ms}ms</span>${vlmNote}`;
  }

  const tbody = document.getElementById('personTable');
  if (!data.analysis.persons.length) {
    tbody.innerHTML = '<tr><td colspan="5" style="color:var(--muted);">未检测到人体目标</td></tr>';
  } else {
    tbody.innerHTML = data.analysis.persons.map((p) => {
      const cls = p.posture === 'fall' ? 'b-fall' : (p.posture === 'sit_squat' ? 'b-sit' : 'b-walk');
      return `<tr>
        <td>#${p.person_idx}</td>
        <td><span class="badge ${cls}">${p.posture_zh}</span></td>
        <td>${p.aspect_ratio}</td>
        <td>${p.torso_angle_deg !== null ? p.torso_angle_deg + '°' : '-'}</td>
        <td>${p.reason}</td>
      </tr>`;
    }).join('');
  }

  if (data.alert_record) {
    prependAlert(data.alert_record);
  }
}

function alertCardHtml(a) {
  const statusColor = a.review_status === '已确认并派员' ? 'var(--green)' : (a.review_status === '已标记误报' ? 'var(--muted)' : 'var(--amber)');
  return `<div class="alert-item" id="alert-${a.alert_id}">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
      <strong style="color:var(--red);">疑似倒地提示 · ${a.alert_id}</strong>
      <span style="color:${statusColor};font-weight:600;" id="status-${a.alert_id}">${a.review_status}</span>
    </div>
    <div class="alert-meta">
      时间：${a.timestamp}<br/>
      位置：${a.camera_location}<br/>
      持续时长：${a.duration_sec}s（阈值 ${a.threshold_sec}s） · 推理：${a.inference_ms}ms
    </div>
    <a href="${API_BASE}/alerts/${a.screenshot_filename}" target="_blank">
      <img src="${API_BASE}/alerts/${a.screenshot_filename}" alt="告警截图" />
    </a>
    <div class="review-row">
      <button class="success" onclick="setReview('${a.alert_id}', '已确认并派员')">人工复核：派员到场</button>
      <button class="secondary" onclick="setReview('${a.alert_id}', '已标记误报')">人工复核：标记误报</button>
    </div>
  </div>`;
}

function renderAlerts(alerts) {
  const box = document.getElementById('alertsList');
  if (!alerts.length) return;
  box.innerHTML = alerts.map(alertCardHtml).join('');
}

function prependAlert(a) {
  const box = document.getElementById('alertsList');
  if (box.textContent.includes('暂无提示记录')) box.innerHTML = '';
  box.insertAdjacentHTML('afterbegin', alertCardHtml(a));
}

async function setReview(alertId, status) {
  const fd = new FormData();
  fd.append('status', status);
  const res = await fetch(`${API_BASE}/api/alerts/${alertId}/review`, { method: 'POST', body: fd });
  if (res.ok) {
    const data = await res.json();
    const el = document.getElementById('status-' + alertId);
    if (el) {
      el.textContent = status;
      el.style.color = status === '已确认并派员' ? 'var(--green)' : 'var(--muted)';
    }
    if (data.db_stats) updateDbStats(data.db_stats);
  }
}

/* ==================== 本地 VLM 开关 ==================== */
function toggleVlmPanel() {
  const on = document.getElementById('useLocalVlm').checked;
  document.getElementById('vlmConfigPanel').style.display = on ? 'flex' : 'none';
}

async function testVlmConnection() {
  const msg = document.getElementById('vlmHealthMsg');
  msg.textContent = '探测中...';
  msg.style.color = 'var(--muted)';
  const url = encodeURIComponent(document.getElementById('vlmBaseUrl').value.trim());
  const res = await fetch(`${API_BASE}/api/vlm/health?base_url=${url}`);
  const data = await res.json();
  if (data.ok) {
    msg.textContent = '已连接，可用模型：' + (data.models.slice(0, 3).join(', ') || '已就绪');
    msg.style.color = 'var(--green)';
  } else {
    msg.textContent = data.error || '连接失败';
    msg.style.color = 'var(--red)';
  }
}

init();
