/**
 * DL-HIDS Dashboard — SPA Router + API Client
 */

const API_BASE = '';

/* ─────────────── STATE ─────────────── */
let predictionLogs = [];
let liveChartInterval = null;
let liveDataInterval = null;

// Start global polling
startLivePolling();

async function startLivePolling() {
  if (liveDataInterval) clearInterval(liveDataInterval);
  fetchLiveStream();
  liveDataInterval = setInterval(fetchLiveStream, 2000);
}

async function fetchLiveStream() {
  try {
    const res = await fetch(`${API_BASE}/live_stream?t=${Date.now()}`);
    if (res.ok) {
      const data = await res.json();
      predictionLogs = data.history.map(item => ({
        ts: item.ts * 1000,
        features: item.features,
        prediction: item.prediction,
        severity: item.severity,
        anomaly_score: item.anomaly_score,
        activity_type: 'Host Activity (Agent)'
      }));
      if (currentPage === 'monitoring') renderMonitorUpdate();
      if (currentPage === 'dashboard') renderDashboardUpdate();
    }
  } catch (err) {
    console.error("Live streaming offline", err);
  }
}

/* ─────────────── ROUTER ─────────────── */
async function navigate(page) {
  currentPage = page;

  // Update sidebar active state
  document.querySelectorAll('.nav-btn[data-page]').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.page === page);
  });

  // Fetch page template
  const content = document.getElementById('content');
  content.innerHTML = '';
  try {
    const res = await fetch(`pages/${page}.html`);
    const html = await res.text();
    content.innerHTML = `<div class="page-enter p-6">${html}</div>`;
  } catch {
    content.innerHTML = `<div class="page-enter p-10 text-center text-slate-400">Page not found.</div>`;
  }

  // Run page-specific init
  clearInterval(liveChartInterval);
  const inits = { dashboard: initDashboard, activity: initActivity, metrics: initMetrics, monitoring: initMonitoring };
  if (inits[page]) inits[page]();
}

/* ─────────────── CLOCK ─────────────── */
function updateClock() {
  const el = document.getElementById('live-clock');
  if (el) el.textContent = new Date().toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}
setInterval(updateClock, 1000);

/* ─────────────── API ─────────────── */
async function apiPredict(features) {
  const res = await fetch(`${API_BASE}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ features }),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

/* ─────────────── DASHBOARD ─────────────── */
function initDashboard() {
  animateBars('analytics-bars');
  animateBars('threat-bars');
  renderDashboardUpdate();
}

function renderDashboardUpdate() {
  renderActivityLog();
  
  // Find dashboard widgets and update
  const anomaliesCount = predictionLogs.filter(p => p.prediction === 'anomaly').length;
  const criticalCount = predictionLogs.filter(p => p.severity === 'high' || p.severity === 'critical').length;
  const totalCount = predictionLogs.length;

  const totalAnomaliesEl = document.querySelector('h2.text-5xl.font-black.mt-2.tracking-tighter');
  if (totalAnomaliesEl) totalAnomaliesEl.innerHTML = `${anomaliesCount}<span class="text-sm font-bold align-bottom ml-1">pts</span>`;

  const totalSysCallsEl = document.querySelector('h3.text-4xl.font-black.tracking-tighter');
  if (totalSysCallsEl) totalSysCallsEl.textContent = totalCount.toLocaleString();
}

function animateBars(id) {
  const container = document.getElementById(id);
  if (!container) return;
  const bars = container.querySelectorAll('.bar');
  bars.forEach((bar, i) => {
    const h = parseInt(bar.dataset.h);
    bar.style.height = '0%';
    setTimeout(() => bar.style.height = h + '%', 80 + i * 50);
  });
}

function renderActivityLog() {
  const tbody = document.getElementById('activity-log-body');
  if (!tbody) return;
  const entries = [
    { time: '14:24:18', type: 'System Call Interface',  score: '0.08', severity: 'normal',  icon: 'done',     iconBg: '#000', iconColor: '#cafd00' },
    { time: '14:23:58', type: 'Memory Buffer Access',   score: '0.42', severity: 'medium',  icon: 'warning',  iconBg: null,   iconColor: '#f59e0b' },
    { time: '14:23:44', type: 'Port Scan Detection',    score: '0.89', severity: 'high',    icon: 'gpp_maybe',iconBg: null,   iconColor: '#dc2626' },
    { time: '14:23:01', type: 'SSH Brute Force',        score: '0.77', severity: 'high',    icon: 'gpp_maybe',iconBg: null,   iconColor: '#dc2626' },
    { time: '14:22:30', type: 'File System Access',     score: '0.11', severity: 'normal',  icon: 'done',     iconBg: '#000', iconColor: '#cafd00' },
  ];
  // Prepend real prediction logs
  predictionLogs.slice().reverse().forEach(l => {
    entries.unshift({
      time: new Date(l.ts).toLocaleTimeString(),
      type: l.activity_type || 'User Prediction',
      score: l.anomaly_score?.toFixed(4) ?? '—',
      severity: l.severity || (l.prediction === 'anomaly' ? 'high' : 'normal'),
      icon: l.prediction === 'anomaly' ? 'gpp_maybe' : 'done',
      iconBg: l.prediction === 'anomaly' ? null : '#000',
      iconColor: l.prediction === 'anomaly' ? '#dc2626' : '#cafd00',
    });
  });

  tbody.innerHTML = entries.map(e => `
    <tr class="border-b border-slate-50/70 hover:bg-slate-50 transition-colors">
      <td class="py-4 px-3 font-medium text-slate-400 text-sm">${e.time}</td>
      <td class="py-4 px-3 font-bold text-sm">${e.type}</td>
      <td class="py-4 px-3 font-mono text-sm ${e.severity==='high'?'text-red-600':e.severity==='medium'?'text-amber-600':''}">${e.score}</td>
      <td class="py-4 px-3"><span class="badge-${e.severity} text-[10px] font-black uppercase px-3 py-1 rounded-full">${e.severity.toUpperCase()}</span></td>
      <td class="py-4 px-3 text-right">
        ${e.iconBg
          ? `<span class="material-symbols-outlined text-sm rounded-full p-1" style="background:${e.iconBg};color:${e.iconColor}">${e.icon}</span>`
          : `<span class="material-symbols-outlined text-sm" style="color:${e.iconColor}">${e.icon}</span>`
        }
      </td>
    </tr>`
  ).join('');
}

/* ─────────────── ACTIVITY INPUT ─────────────── */
function initActivity() {
  // Stepper buttons
  document.querySelectorAll('.stepper-inc').forEach(btn => {
    btn.addEventListener('click', () => {
      const inp = btn.closest('.stepper').querySelector('.stepper-input');
      inp.value = parseInt(inp.value || 0) + 1;
    });
  });
  document.querySelectorAll('.stepper-dec').forEach(btn => {
    btn.addEventListener('click', () => {
      const inp = btn.closest('.stepper').querySelector('.stepper-input');
      inp.value = Math.max(0, parseInt(inp.value || 0) - 1);
    });
  });

  // Toggle buttons
  document.querySelectorAll('.toggle-group').forEach(group => {
    group.querySelectorAll('button').forEach(btn => {
      btn.addEventListener('click', () => {
        group.querySelectorAll('button').forEach(b => b.classList.remove('active-toggle'));
        btn.classList.add('active-toggle');
        const hiddenInput = group.nextElementSibling;
        if (hiddenInput) hiddenInput.value = btn.dataset.val;
      });
    });
  });

  // Predict form
  const form = document.getElementById('predict-form');
  if (form) form.addEventListener('submit', handlePrediction);

  // Reset
  const resetBtn = document.getElementById('reset-btn');
  if (resetBtn) resetBtn.addEventListener('click', () => {
    form?.reset();
    document.querySelectorAll('.stepper-input').forEach(i => i.value = 0);
    updatePredictionPanel({ status: 'Pending', score: 0, severity: null });
  });
}

async function handlePrediction(e) {
  e.preventDefault();
  const btn = document.getElementById('predict-btn');
  if (btn) { btn.disabled = true; btn.textContent = 'Analyzing…'; }

  const getVal = id => { const el = document.getElementById(id); return el ? (el.type === 'number' ? parseFloat(el.value) : el.value) : 0; };
  const features = {
    duration: getVal('f_duration'), protocol_type: getVal('f_protocol'),
    service: getVal('f_service'), flag: getVal('f_flag'),
    src_bytes: getVal('f_src_bytes'), dst_bytes: getVal('f_dst_bytes'),
    land: getVal('f_land'), wrong_fragment: getVal('f_wrong_fragment'), urgent: getVal('f_urgent'), hot: getVal('f_hot'),
    num_failed_logins: getVal('f_failed_logins'),
    logged_in: getVal('f_logged_in'),
    num_compromised: getVal('f_num_compromised'), root_shell: getVal('f_root_shell'),
    su_attempted: getVal('f_su_attempted'),
    num_root: getVal('f_num_root'), num_file_creations: getVal('f_file_creations'),
    num_shells: getVal('f_num_shells'),
    num_access_files: getVal('f_access_files'), num_outbound_cmds: getVal('f_num_outbound_cmds'),
    is_host_login: getVal('f_is_host_login'), is_guest_login: getVal('f_guest_login'),
    count: getVal('f_count') || 8, srv_count: getVal('f_srv_count') || 8,
    serror_rate: getVal('f_serror_rate'), srv_serror_rate: getVal('f_srv_serror_rate'), 
    rerror_rate: getVal('f_rerror_rate'), srv_rerror_rate: getVal('f_srv_rerror_rate'),
    same_srv_rate: getVal('f_same_srv_rate'), diff_srv_rate: getVal('f_diff_srv_rate'),
    srv_diff_host_rate: getVal('f_srv_diff_host'),
    dst_host_count: getVal('f_dst_host_count') || 9, dst_host_srv_count: getVal('f_dst_host_srv_count') || 9,
    dst_host_same_srv_rate: getVal('f_dst_host_same_srv_rate'), dst_host_diff_srv_rate: getVal('f_dst_host_diff_srv_rate'),
    dst_host_same_src_port_rate: getVal('f_dst_host_same_src_port_rate'), dst_host_srv_diff_host_rate: getVal('f_dst_host_srv_diff_host_rate'),
    dst_host_serror_rate: getVal('f_dst_serror'), dst_host_srv_serror_rate: getVal('f_dst_host_srv_serror_rate'),
    dst_host_rerror_rate: getVal('f_dst_rerror'), dst_host_srv_rerror_rate: getVal('f_dst_host_srv_rerror_rate'),
  };

  try {
    const result = await apiPredict(features);
    result.ts = Date.now();
    predictionLogs.push(result);
    updatePredictionPanel(result);
  } catch (err) {
    updatePredictionPanel({ status: 'API Offline', score: 0, severity: null, error: err.message });
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = 'Predict Activity'; }
  }
}

function updatePredictionPanel(result) {
  const statusEl = document.getElementById('pred-status');
  const scoreEl  = document.getElementById('pred-score');
  const barEl    = document.getElementById('pred-bar');
  const sevEls   = document.querySelectorAll('.sev-item');

  if (statusEl) {
    const isAnomaly = result.prediction === 'anomaly';
    statusEl.textContent = result.error ? 'Error' : (isAnomaly ? 'ANOMALY' : (result.status || (result.prediction === 'normal' ? 'Normal' : 'Pending')));
    statusEl.className = 'text-3xl font-bold font-headline ' + (isAnomaly ? 'text-red-600' : result.error ? 'text-amber-600' : 'text-on-surf');
  }
  const score = result.anomaly_score ?? result.score ?? 0;
  if (scoreEl) scoreEl.textContent = (score * 100).toFixed(2) + '%';
  if (barEl)   barEl.style.width = Math.min(score * 100, 100) + '%';

  // Severity highlight
  const sev = result.severity || (score > 0.7 ? 'high' : score > 0.3 ? 'medium' : 'low');
  sevEls.forEach(el => {
    el.classList.toggle('ring-2', el.dataset.sev === sev);
    el.style.ringColor = '#cafd00';
    el.style.opacity = el.dataset.sev === sev ? '1' : '0.4';
  });
}

/* ─────────────── MODEL METRICS ─────────────── */
async function initMetrics() {
  // Try fetching real metrics
  try {
    const res = await fetch(`${API_BASE}/metrics`);
    if (res.ok) {
      const data = await res.json();
      updateMetricCards(data);
    }
  } catch { /* Use static values already in HTML */ }
}

function updateMetricCards(data) {
  const fields = { 'metric-accuracy': data.accuracy, 'metric-precision': data.precision, 'metric-recall': data.recall, 'metric-f1': data.f1_score };
  Object.entries(fields).forEach(([id, val]) => {
    const el = document.getElementById(id);
    if (el && val !== undefined) el.textContent = parseFloat(val).toFixed(4);
  });
}

/* ─────────────── LIVE MONITORING ─────────────── */
function initMonitoring() {
  renderMonitorUpdate();
}

function renderMonitorUpdate() {
  // Update Neural Stream chart with last 20 anomaly scores
  const bars = document.querySelectorAll('#monitor-bars .bar');
  const recentScores = predictionLogs.slice(-bars.length);
  
  bars.forEach((bar, idx) => {
    if (idx < recentScores.length) {
      const log = recentScores[idx];
      const score = log.anomaly_score || 0;
      const h = Math.min(Math.max((score / 0.05) * 100, 5), 100); 
      bar.style.height = h + '%';
      bar.style.background = log.prediction === 'anomaly' ? (log.severity === 'high' ? '#dc2626' : '#f59e0b') : 'rgba(202,253,0,0.5)';
    } else {
      bar.style.height = '0%';
    }
  });

  // Terminal log
  const consoleEl = document.getElementById('hids-console');
  if (consoleEl && predictionLogs.length > 0) {
      consoleEl.innerHTML = '';
      const recentLogs = predictionLogs.slice(-15);
      recentLogs.forEach(log => {
          const ts = new Date(log.ts).toLocaleTimeString();
          const p = document.createElement('p');
          if (log.prediction === 'anomaly') {
              p.innerHTML = `<span style="color:rgba(202,253,0,0.4)">[${ts}]</span> <span class="font-bold text-red-500">ALERT:</span> Threat ${log.severity.toUpperCase()} - Score: ${log.anomaly_score.toFixed(4)}`;
          } else {
              p.innerHTML = `<span style="color:rgba(202,253,0,0.4)">[${ts}]</span> <span class="font-bold text-lime-dim">INFO:</span> Traffic Normal - Score: ${log.anomaly_score.toFixed(4)}`;
          }
          consoleEl.appendChild(p);
      });
      consoleEl.scrollTop = consoleEl.scrollHeight;
  }

  renderMonitorPredictions();
}



function renderMonitorPredictions() {
  const list = document.getElementById('prediction-list');
  if (!list) return;
  predictionLogs.slice().reverse().slice(0, 5).forEach(log => {
    const isAnomaly = log.prediction === 'anomaly';
    const card = document.createElement('div');
    card.className = 'bg-white p-5 rounded-lg border-l-4 hover:scale-[1.02] transition-transform duration-300';
    card.style.borderColor = isAnomaly ? '#b02500' : '#4e6300';
    card.innerHTML = `
      <div class="flex justify-between items-start mb-2">
        <span class="text-[10px] font-bold uppercase tracking-wider ${isAnomaly ? 'text-red-600' : ''}" style="${isAnomaly ? '' : 'color:#4e6300'}">${isAnomaly ? 'Potential Threat' : 'Benign Traffic'}</span>
        <span class="text-xs font-mono font-bold ${isAnomaly ? 'text-red-600' : ''}">${((log.anomaly_score||0)*100).toFixed(1)}% Prob.</span>
      </div>
      <p class="text-sm font-semibold mb-1">User Prediction</p>
      <div class="flex justify-between text-[11px] text-outline font-medium">
        <span>Severity: ${(log.severity||'—').toUpperCase()}</span>
        <span>just now</span>
      </div>`;
    list.prepend(card);
  });
}

/* ─────────────── THEME ─────────────── */
function toggleTheme() {
  document.documentElement.classList.toggle('dark');
}

/* ─────────────── AUTOFILL PARAMETERS ─────────────── */
window.autofill = function(type) {
  const defaults = {
    normal: { f_logged_in: 1, f_failed_logins: 0, f_file_creations: 2, f_access_files: 4, f_count: 8, f_srv_count: 8, f_num_shells: 0, f_root_shell: 0 },
    low: { f_guest_login: 1, f_failed_logins: 4, f_count: 22, f_access_files: 15, f_file_creations: 10 },
    medium: { f_failed_logins: 12, f_count: 60, f_file_creations: 25, f_num_shells: 2, f_num_compromised: 2 },
    high: { f_root_shell: 1, f_su_attempted: 1, f_num_root: 2, f_num_compromised: 5, f_file_creations: 80, f_num_shells: 5, f_count: 150 }
  };
  
  // Reset numeric inputs to base 0 except specifically
  document.querySelectorAll('.stepper-input, .input-pill').forEach(el => {
    if(el.type === 'number' && !el.id.includes('rate') && !['f_src_bytes', 'f_dst_bytes'].includes(el.id)) el.value = 0;
  });
  
  const data = defaults[type];
  if (!data) return;
  
  for (const key in data) {
    const el = document.getElementById(key);
    if(el) {
       el.value = data[key];
       if(el.type === 'hidden' && el.previousElementSibling?.classList.contains('toggle-group')) {
         const btns = el.previousElementSibling.querySelectorAll('button');
         btns.forEach(b => b.classList.toggle('active-toggle', b.dataset.val == data[key]));
       }
       if(el.type === 'checkbox') {
         el.checked = (data[key] == 1);
       }
    }
  }
}

/* ─────────────── BOOT ─────────────── */
navigate('dashboard');
