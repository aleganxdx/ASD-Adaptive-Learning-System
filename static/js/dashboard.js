/**
 * dashboard.js — ASD Adaptive Learning System
 * =============================================
 * All dashboard logic: session control, backend polling,
 * Chart.js updates, UI state management, CSV export.
 *
 * Extracted from inline <script> in index.html.
 */

const POLL_MS = 500;
let polling = false;
let pollTimer = null;
let voiceTimer = null;
let chart = null;
let logCleared = false;
let emotionCounts = {};
let sessionData = [];
let lastRecordedTime = null;

// ── Helper: fetch with JSON Accept header (fixes auth redirect issue) ─────
function apiFetch(url, opts) {
  const defaults = { headers: { 'Accept': 'application/json' } };
  return fetch(url, Object.assign(defaults, opts)).then(r => {
    if (r.status === 401) { window.location.href = '/login'; throw new Error('session expired'); }
    return r.json();
  });
}

// ── Chart init ────────────────────────────────────────
function initChart() {
  const ctx = document.getElementById('attChart').getContext('2d');
  chart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: [],
      datasets: [
        { label: 'Attention %', data: [], borderColor: '#5c6bc0', backgroundColor: 'rgba(92,107,192,0.08)', fill: true, tension: 0.4, pointRadius: 0, borderWidth: 2 },
        { label: 'Engaged (100=yes)', data: [], borderColor: '#1b6e4b', backgroundColor: 'rgba(27,110,75,0.06)', fill: true, tension: 0, pointRadius: 0, borderWidth: 1, stepped: true }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { display: false }, ticks: { font: { size: 10 }, maxTicksLimit: 12 } },
        y: { min: 0, max: 100, grid: { color: 'rgba(0,0,0,0.04)' }, ticks: { font: { size: 10 } } }
      }
    }
  });
}

// ── Session control ───────────────────────────────────
function startSession() {
  document.getElementById('startBtn').disabled = true;
  document.getElementById('sessionLabel').textContent = 'Starting...';
  apiFetch('/start_camera')
    .then(() => {
        // Reset UI metrics to avoid stale values from previous sessions
        sessionData = [];
        lastRecordedTime = null;
        safeSetText('attScore', '0%');
        safeSetText('aFace', '❌ No');
        safeSetClass('aFace', 'av r');
        safeSetStyle('camOff', 'display', 'flex');
        safeSetStyle('camImg', 'display', 'none');
        safeSetStyle('camRec', 'display', 'none');
        safeSetText('ringPct', '0%');
        const ring = document.getElementById('attRing');
        if (ring) ring.style.strokeDashoffset = 289;

        // Reset AI Brain elements
        const brainAttRing = document.getElementById('brainAttRing');
        if (brainAttRing) brainAttRing.style.strokeDashoffset = 314;
        safeSetText('brainAttScore', '0%');
        safeSetText('brainAttStatus', 'Idle');
        safeSetText('brainEmo', '😐 Neutral');
        safeSetText('brainDiff', 'Easy');
        safeSetText('brainPoints', '0 XP');
        safeSetText('brainStreak', '0 🔥');
        safeSetStyle('brainMasteryBar', 'width', '0%');
        safeSetText('brainMasteryPct', '0%');
        const badgesContainer = document.getElementById('badgesContainer');
        if (badgesContainer) {
          badgesContainer.innerHTML = '<span class="no-badges">No badges earned yet. Keep learning! 🌟</span>';
        }

      polling = true;
      document.getElementById('stopBtn').disabled = false;
      document.getElementById('cStartBtn').classList.remove('on');
      document.getElementById('cStopBtn').classList.add('on');
      document.getElementById('sessionLabel').textContent = 'Live';
      startVoice();
      pollLoop();
      addLog('Session started — emotion_model.h5 loaded', '#1b6e4b');
      addLog('Haar Cascade face detector initialized', '#5c6bc0');
      addLog('Contextual bandit policy ready', '#6d28d9');
    })
    .catch(e => {
      if (e.message !== 'session expired') {
        document.getElementById('startBtn').disabled = false;
        document.getElementById('sessionLabel').textContent = 'Ready';
        addLog('⚠ Could not connect to Flask backend. Is app.py running?', '#991b1b');
      }
    });
}

function stopSession() {
  polling = false;
  clearTimeout(pollTimer);
  apiFetch('/stop_camera').catch(() => {});
  document.getElementById('startBtn').disabled = false;
  document.getElementById('stopBtn').disabled = true;
  document.getElementById('cStartBtn').classList.add('on');
  document.getElementById('cStopBtn').classList.remove('on');
  document.getElementById('sessionLabel').textContent = 'Stopped';
  document.getElementById('camOff').style.display = 'flex';
  document.getElementById('camImg').style.display = 'none';
  document.getElementById('camRec').style.display = 'none';
  stopVoice();
  addLog('Session ended — report saved', '#991b1b');

  // --- Calculate Session Summary Statistics ---
  let avgAttention = 0;
  if (sessionData.length > 0) {
    const sum = sessionData.reduce((acc, s) => acc + s.attention, 0);
    avgAttention = Math.round(sum / sessionData.length);
  }

  let dominantEmotion = 'Neutral';
  let domEmoji = '😐';
  if (sessionData.length > 0) {
    const counts = {};
    sessionData.forEach(s => counts[s.emotion] = (counts[s.emotion] || 0) + 1);
    let maxCount = 0;
    Object.entries(counts).forEach(([emo, count]) => {
      if (count > maxCount) {
        maxCount = count;
        dominantEmotion = emo;
      }
    });
    const emojis = { Happy: '😊', Neutral: '😐', Sad: '😢', Angry: '😠' };
    domEmoji = emojis[dominantEmotion] || '😐';
  }

  // Retrieve current reward XP points and streak
  const pointsText = document.getElementById('brainPoints') ? document.getElementById('brainPoints').textContent : '0 XP';
  const pointsVal = parseInt(pointsText) || 0;
  const streakText = document.getElementById('brainStreak') ? document.getElementById('brainStreak').textContent : '0 🔥';
  const streakVal = parseInt(streakText) || 0;

  // Calculate composite performance score
  const performanceScore = Math.round((avgAttention * 0.6) + (Math.min(100, pointsVal) * 0.4));

  // Populate and display End Session Summary Modal
  safeSetText('sumAvgAttention', avgAttention + '%');
  safeSetText('sumEmoEmoji', domEmoji);
  safeSetText('sumDominantEmotion', dominantEmotion);
  safeSetText('sumActivitiesCompleted', pointsText);
  safeSetText('sumPerformanceScore', performanceScore + '%');

  // Populate badges in the summary modal
  const sumBadgesFlex = document.getElementById('sumBadgesFlex');
  if (sumBadgesFlex) {
    sumBadgesFlex.innerHTML = '';
    const earned = getEarnedBadges(pointsVal, streakVal, null);
    if (earned.length === 0) {
      sumBadgesFlex.innerHTML = '<span class="no-badges">No badges earned in this session.</span>';
    } else {
      earned.forEach(b => {
        const item = document.createElement('div');
        item.className = 'badge-item ' + b.class;
        item.innerHTML = `<span class="badge-icon">${b.icon}</span><span class="badge-tooltip">${b.name}: ${b.desc}</span>`;
        sumBadgesFlex.appendChild(item);
      });
    }
  }

  // Show the modal
  const modal = document.getElementById('summaryModal');
  if (modal) modal.style.display = 'flex';
}

// ── Poll backend ──────────────────────────────────────
function pollLoop() {
  if (!polling) return;
  apiFetch('/get_state')
    .then(d => {
      updateUI(d);
      pollTimer = setTimeout(pollLoop, POLL_MS);
      setConnected(true);
    })
    .catch(e => {
      if (e.message !== 'session expired') {
        setConnected(false);
        pollTimer = setTimeout(pollLoop, 2000);
      }
    });
}

// Helper for defensive programming
function safeSetText(id, text) {
  const el = document.getElementById(id);
  if (el) el.textContent = text;
  return el;
}

function safeSetStyle(id, prop, val) {
  const el = document.getElementById(id);
  if (el) el.style[prop] = val;
  return el;
}

function safeSetClass(id, className) {
  const el = document.getElementById(id);
  if (el) el.className = className;
  return el;
}

// Web Audio sound effects
let audioCtx = null;
function getAudioContext() {
  if (!audioCtx) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  }
  return audioCtx;
}

function playRewardSound() {
  try {
    const ctx = getAudioContext();
    if (ctx.state === 'suspended') ctx.resume();
    
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.connect(gain);
    gain.connect(ctx.destination);
    
    osc.type = 'sine';
    const t = ctx.currentTime;
    osc.frequency.setValueAtTime(523.25, t); // C5
    osc.frequency.setValueAtTime(659.25, t + 0.08); // E5
    osc.frequency.setValueAtTime(783.99, t + 0.16); // G5
    osc.frequency.setValueAtTime(1046.50, t + 0.24); // C6
    
    gain.gain.setValueAtTime(0.12, t);
    gain.gain.exponentialRampToValueAtTime(0.01, t + 0.35);
    
    osc.start(t);
    osc.stop(t + 0.35);
  } catch (e) {
    console.warn('Web Audio chime blocked/failed:', e);
  }
}

function playSadSound() {
  try {
    const ctx = getAudioContext();
    if (ctx.state === 'suspended') ctx.resume();
    
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.connect(gain);
    gain.connect(ctx.destination);
    
    osc.type = 'triangle';
    const t = ctx.currentTime;
    osc.frequency.setValueAtTime(220, t); // A3
    osc.frequency.linearRampToValueAtTime(110, t + 0.25); // A2
    
    gain.gain.setValueAtTime(0.12, t);
    gain.gain.exponentialRampToValueAtTime(0.01, t + 0.25);
    
    osc.start(t);
    osc.stop(t + 0.25);
  } catch (e) {
    console.warn('Web Audio buzzer blocked/failed:', e);
  }
}

// Emitters for Confetti
function triggerConfetti() {
  const container = document.body;
  const colors = ['#FF6B6B', '#7CB9E8', '#77DD77', '#FFD93D', '#B19CD9', '#FFB6C1'];
  for (let i = 0; i < 40; i++) {
    const p = document.createElement('div');
    p.className = 'confetti-particle';
    p.style.background = colors[Math.floor(Math.random() * colors.length)];
    p.style.left = '50%';
    p.style.top = '50%';
    p.style.width = (5 + Math.random() * 8) + 'px';
    p.style.height = (5 + Math.random() * 8) + 'px';
    p.style.transform = `translate(-50%, -50%) rotate(${Math.random() * 360}deg)`;
    
    const angle = Math.random() * Math.PI * 2;
    const velocity = 60 + Math.random() * 120;
    const tx = Math.cos(angle) * velocity;
    const ty = Math.sin(angle) * velocity - (60 + Math.random() * 80); // upward physics
    
    p.style.setProperty('--tx', `${tx}px`);
    p.style.setProperty('--ty', `${ty}px`);
    
    p.style.animation = 'confetti-fall 0.8s cubic-bezier(0.1, 0.8, 0.3, 1) forwards';
    container.appendChild(p);
    
    setTimeout(() => p.remove(), 800);
  }
}

function triggerSparkleAnimation() {
  const centerPanel = document.getElementById('centerPanel');
  if (centerPanel) {
    centerPanel.classList.add('sparkle-transition');
    setTimeout(() => centerPanel.classList.remove('sparkle-transition'), 600);
  }
}

// Milestone Badge calculator
function getEarnedBadges(points, streak, history) {
  const list = [];
  if (points >= 50) {
    list.push({ name: 'Bronze Focus', desc: 'Reached 50 XP!', icon: '🥉', class: 'bronze' });
  }
  if (points >= 100) {
    list.push({ name: 'Silver Focus', desc: 'Reached 100 XP!', icon: '🥈', class: 'silver' });
  }
  if (points >= 200) {
    list.push({ name: 'Gold Focus', desc: 'Reached 200 XP!', icon: '🥇', class: 'gold' });
  }
  if (streak >= 5) {
    list.push({ name: 'Streak Master', desc: '5 correct answers in a row!', icon: '🔥', class: 'streak-master' });
  }
  
  if (history && history.length >= 5) {
    const last5 = history.slice(-5);
    const guru = last5.every(h => h.attention >= 80);
    if (guru) {
      list.push({ name: 'Attention Guru', desc: 'Maintained attention above 80%!', icon: '👑', class: 'attention-guru' });
    }
  }
  return list;
}

function updateUI(d) {
  const att = d.attention != null ? d.attention : 0;
  const emo = d.emotion || 'Neutral';
  const emoji = d.emoji || '😐';
  const c = d.content || {};
  const points = d.points != null ? d.points : 0;
  const streak = d.streak != null ? d.streak : 0;
  const mastery = d.mastery != null ? d.mastery : 0;
  const difficulty = d.difficulty || 'Easy';

  // Accumulate session log data (once per second to prevent duplicate entries from 500ms polling)
  if (d.camera_running && d.session_time && d.session_time !== lastRecordedTime) {
    lastRecordedTime = d.session_time;
    sessionData.push({
      time: d.session_time,
      emotion: emo,
      attention: att,
      engagement: d.engagement || (att >= 50 ? 'engaged' : 'disengaged')
    });
  }

  // Safely update DOM targets (left camera overlay)
  safeSetText('attScore', att + '%');
  safeSetText('attStatus', d.engagement === 'engaged' ? '✅ Engaged' : '⚠️ Low attention');
  safeSetStyle('attStatus', 'color', d.engagement === 'engaged' ? 'var(--green)' : 'var(--amber)');

  safeSetText('emoDisplay', emoji + ' ' + emo);
  safeSetText('emoConf', 'Confidence: ' + (d.confidence > 0 ? d.confidence + '%' : '--'));

  // Update Face, Voice, Fused Emotion displays in Emotion Hub
  const emoEmojis = { Happy: '😊', Neutral: '😐', Sad: '😢', Angry: '😠' };
  const faceEmoji = emoEmojis[emo] || '😐';
  safeSetText('faceEmoDisplay', faceEmoji + ' ' + emo);
  
  const voiceEmo = d.voice_emotion || 'Neutral';
  safeSetText('voiceEmoDisplay', '🎤 ' + voiceEmo);
  
  const fusedEmo = d.fused_emotion || 'Neutral';
  const fusedEmoji = d.fused_emoji || '😐';
  safeSetText('fusedEmoDisplay', fusedEmoji + ' ' + fusedEmo);

  safeSetText('contentLevel', c.mode || '--');
  safeSetText('contentType', c.title || '--');

  // Left camera card mini SVG attention ring
  const ring = document.getElementById('attRing');
  if (ring) {
    const circ = 289;
    const offset = circ - (att / 100) * circ;
    ring.style.strokeDashoffset = offset;
    ring.style.stroke = att >= 70 ? '#1b6e4b' : att >= 45 ? '#92400e' : '#991b1b';
  }
  safeSetText('ringPct', att + '%');

  // Face / session targets
  safeSetText('aFace', d.face_detected ? '✅ Yes' : '❌ No');
  safeSetClass('aFace', 'av ' + (d.face_detected ? 'g' : 'r'));
  safeSetText('aEng', d.engagement || '--');
  safeSetClass('aEng', 'av ' + (d.engagement === 'engaged' ? 'g' : 'a'));
  safeSetText('aTime', d.session_time || '00:00');
  safeSetText('aEngPct', (d.engaged_pct || 0) + '%');

  // Sidebar hidden/legacy stats
  safeSetText('sbAtt', att + '%');
  safeSetText('sbEng', (d.engaged_pct || 0) + '%');
  safeSetText('sbAlerts', d.alerts || 0);

  // Chip highlights
  document.querySelectorAll('.echip').forEach(c => c.classList.remove('active'));
  const chip = document.querySelector(`.echip[data-e="${d.emotion}"]`);
  if (chip) chip.classList.add('active');

  // Update history metrics
  if (d.history && d.history.length > 0) {
    const counts = {};
    d.history.forEach(h => counts[h.emotion] = (counts[h.emotion] || 0) + 1);
    const total = d.history.length;
    Object.entries(counts).forEach(([e, cnt]) => {
      safeSetText('ep-' + e, Math.round(cnt / total * 100) + '%');
    });
  }

  // Center panel descriptions
  safeSetText('cbTitle', c.title || '--');
  safeSetText('cbBody', c.desc || '--');
  const diffEl = safeSetText('cbDiff', difficulty);
  if (diffEl) {
    diffEl.className = 'dpill ' + (difficulty === 'Easy' ? 'de' : difficulty === 'Medium' ? 'dm' : 'dh');
  }

  // Active game border golden glow when attention is high
  const centerPanel = document.getElementById('centerPanel');
  if (centerPanel) {
    if (att >= 75) {
      centerPanel.classList.add('high-attention-glow');
    } else {
      centerPanel.classList.remove('high-attention-glow');
    }
  }

  // Bandit recommendations (hidden cards)
  const modeMap = { visual: 0, calm: 2, break: 2 };
  const activeRec = modeMap[c.mode] !== undefined ? modeMap[c.mode] : 0;
  ['rb0','rb1','rb2'].forEach((id, i) => {
    const el = document.getElementById(id);
    if (el) el.classList.toggle('ar', i === activeRec);
  });
  safeSetText('rbDesc', c.desc || '');

  // AI Brain Panel real-time updates
  const brainAttRing = document.getElementById('brainAttRing');
  if (brainAttRing) {
    const brainCirc = 314;
    const brainOffset = brainCirc - (att / 100) * brainCirc;
    brainAttRing.style.strokeDashoffset = brainOffset;
    brainAttRing.style.stroke = att >= 75 ? 'var(--green)' : att >= 40 ? 'var(--amber)' : 'var(--red)';
  }
  safeSetText('brainAttScore', att + '%');
  const brainAttStatus = safeSetText('brainAttStatus', d.engagement === 'engaged' ? 'Focused 🧠' : 'Refocusing 👀');
  if (brainAttStatus) {
    brainAttStatus.style.color = d.engagement === 'engaged' ? 'var(--green)' : 'var(--amber)';
  }
  safeSetText('brainEmo', emoji + ' ' + emo);
  const brainDiff = safeSetText('brainDiff', difficulty);
  if (brainDiff) {
    brainDiff.className = 'metric-val diff-' + difficulty.toLowerCase();
  }
  safeSetText('brainPoints', points + ' XP');
  safeSetText('brainStreak', streak + ' 🔥');
  safeSetStyle('brainMasteryBar', 'width', mastery + '%');
  safeSetText('brainMasteryPct', mastery + '%');

  // Badges rendering
  const badgesContainer = document.getElementById('badgesContainer');
  if (badgesContainer) {
    badgesContainer.innerHTML = '';
    const earned = getEarnedBadges(points, streak, d.history);
    if (earned.length === 0) {
      badgesContainer.innerHTML = '<span class="no-badges">No badges earned yet. Keep learning! 🌟</span>';
    } else {
      earned.forEach(b => {
        const item = document.createElement('div');
        item.className = 'badge-item ' + b.class;
        item.innerHTML = `<span class="badge-icon">${b.icon}</span><span class="badge-tooltip">${b.name}: ${b.desc}</span>`;
        badgesContainer.appendChild(item);
      });
    }
  }

  // Chart
  if (chart) {
    const t = d.session_time || '0s';
    chart.data.labels.push(t);
    chart.data.datasets[0].data.push(att);
    chart.data.datasets[1].data.push(d.engagement === 'engaged' ? 100 : 0);
    if (chart.data.labels.length > 60) {
      chart.data.labels.shift();
      chart.data.datasets.forEach(ds => ds.data.shift());
    }
    chart.update('none');
  }

  // Legacy progress bar
  safeSetStyle('engBar', 'width', (d.engaged_pct || 0) + '%');
  safeSetText('engPctVal', (d.engaged_pct || 0) + '%');

  // Video base64
  if (d.frame_b64) {
    const img = document.getElementById('camImg');
    if (img) {
      img.src = 'data:image/jpeg;base64,' + d.frame_b64;
      img.style.display = 'block';
    }
    safeSetStyle('camOff', 'display', 'none');
    const camRec = safeSetText('camRec', '● REC · FPS:' + (d.fps || '–'));
    if (camRec) camRec.style.display = 'block';
  }

  // Push to local metrics
  sessionData.push({ time: d.session_time, emotion: d.emotion, attention: att });
  if (sessionData.length % 8 === 0) {
    addLog(`Emotion: ${d.emoji} ${d.emotion} (${d.confidence}%) → ${c.title}`, '#5c6bc0');
  }
  if (att < 35 && d.face_detected) {
    addLog(`⚠ Low attention (${att}%) — switching to ${c.title}`, '#92400e');
  }
}

// ── UI helpers ────────────────────────────────────────
function setConnected(ok) {
  document.getElementById('csDot').style.background = ok ? 'var(--green)' : 'var(--red)';
  document.getElementById('csText').textContent = ok ? 'Flask API connected' : 'Reconnecting...';
}

function addLog(msg, color) {
  const list = document.getElementById('logList');
  if (!logCleared) { list.innerHTML = ''; logCleared = true; }
  const now = new Date().toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  const el = document.createElement('div');
  el.className = 'le';
  el.innerHTML = `<div class="lt">${now}</div><div class="ld" style="background:${color}"></div><div class="lm">${msg}</div>`;
  list.insertBefore(el, list.firstChild);
  while (list.children.length > 25) list.removeChild(list.lastChild);
}

// Web Audio WAV recording variables
let micAudioContext = null;
let micMediaStream = null;
let micScriptNode = null;
let micSourceNode = null;
let micAudioBuffers = [];
let micRecordInterval = null;

function startVoice() {
  document.getElementById('vLabel').textContent = 'Analyzing voice tone...';
  voiceTimer = setInterval(() => {
    document.querySelectorAll('.vb').forEach(b => {
      const h = Math.floor(8 + Math.random() * 85);
      b.style.height = h + '%';
      b.style.background = h > 55 ? '#5c6bc0' : '#c7cce8';
    });
  }, 110);

  // Initialize Web Audio Microphone recording
  micAudioBuffers = [];
  navigator.mediaDevices.getUserMedia({ audio: true })
    .then(stream => {
      micMediaStream = stream;
      micAudioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
      micSourceNode = micAudioContext.createMediaStreamSource(stream);
      
      micScriptNode = micAudioContext.createScriptProcessor(4096, 1, 1);
      micScriptNode.onaudioprocess = function(e) {
        if (!polling) return;
        const channelData = e.inputBuffer.getChannelData(0);
        micAudioBuffers.push(new Float32Array(channelData));
      };
      
      micSourceNode.connect(micScriptNode);
      micScriptNode.connect(micAudioContext.destination);
      
      // Upload audio slice every 3 seconds
      micRecordInterval = setInterval(sendAudioChunkToServer, 3000);
      console.log("[INFO] Web Audio microphone recording started");
    })
    .catch(err => {
      console.warn("[WARN] Microphone access failed or denied:", err);
      addLog("🎤 Microphone unavailable — using facial emotion only", "#92400e");
    });
}

function stopVoice() {
  clearInterval(voiceTimer);
  document.querySelectorAll('.vb').forEach(b => { b.style.height = '10%'; b.style.background = 'var(--accent-l)'; });
  document.getElementById('vLabel').textContent = 'Not active';

  // Stop Web Audio recording
  if (micRecordInterval) {
    clearInterval(micRecordInterval);
    micRecordInterval = null;
  }
  if (micScriptNode) {
    micScriptNode.disconnect();
    micScriptNode = null;
  }
  if (micSourceNode) {
    micSourceNode.disconnect();
    micSourceNode = null;
  }
  if (micAudioContext) {
    if (micAudioContext.state !== 'closed') {
      micAudioContext.close();
    }
    micAudioContext = null;
  }
  if (micMediaStream) {
    micMediaStream.getTracks().forEach(track => track.stop());
    micMediaStream = null;
  }
  micAudioBuffers = [];
  console.log("[INFO] Web Audio microphone recording stopped");
}

function sendAudioChunkToServer() {
  if (micAudioBuffers.length === 0) return;
  
  const buffers = micAudioBuffers;
  micAudioBuffers = []; // Clear for next chunk
  
  let totalLength = 0;
  for (let i = 0; i < buffers.length; i++) {
    totalLength += buffers[i].length;
  }
  
  const merged = new Float32Array(totalLength);
  let offset = 0;
  for (let i = 0; i < buffers.length; i++) {
    merged.set(buffers[i], offset);
    offset += buffers[i].length;
  }
  
  const wavBlob = encodeWAV(merged, 16000);
  const formData = new FormData();
  formData.append("audio", wavBlob, "voice.wav");
  
  fetch("/api/voice-emotion", {
    method: "POST",
    headers: { 'Accept': 'application/json' },
    body: formData
  })
    .then(r => r.json())
    .then(data => {
      console.log("[DEBUG] Voice Emotion upload response:", data);
      if (data.success) {
        if (data.voice_emotion !== "Neutral") {
          addLog(`🎤 Voice emotion detected: ${data.voice_emotion} (${Math.round(data.voice_confidence)}%)`, '#6d28d9');
        }
      }
    })
    .catch(err => {
      console.warn("[WARN] Voice upload failed:", err);
    });
}

function encodeWAV(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  
  writeString(view, 0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(view, 8, 'WAVE');
  writeString(view, 12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // Mono channel
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true); // 16-bit
  writeString(view, 36, 'data');
  view.setUint32(40, samples.length * 2, true);
  
  floatTo16BitPCM(view, 44, samples);
  return new Blob([view], { type: 'audio/wav' });
}

function floatTo16BitPCM(output, offset, input) {
  for (let i = 0; i < input.length; i++, offset += 2) {
    let s = Math.max(-1, Math.min(1, input[i]));
    output.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
}

function writeString(view, offset, string) {
  for (let i = 0; i < string.length; i++) {
    view.setUint8(offset + i, string.charCodeAt(i));
  }
}

function exportCSV() {
  const rows = [['Time', 'Emotion', 'Attention', 'Engagement']];
  sessionData.forEach(r => rows.push([r.time, r.emotion, r.attention, r.attention >= 60 ? 'engaged' : 'disengaged']));
  const blob = new Blob([rows.map(r => r.join(',')).join('\n')], { type: 'text/csv' });
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
  a.download = 'session_report.csv'; a.click();
}

// Clock
setInterval(() => {
  document.getElementById('clockEl').textContent = new Date().toLocaleTimeString('en-IN');
}, 1000);

// ── Initial connection check on page load ──────────────
apiFetch('/me').then(() => setConnected(true)).catch(() => setConnected(false));

initChart();
