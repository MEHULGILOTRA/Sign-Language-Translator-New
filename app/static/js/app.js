/**
 * Sign Language Translator — Frontend v3.0
 *
 * Features:
 *  1.  Real-time webcam → WebSocket → prediction display
 *  2.  Word boundary detection: 1.5 s silence → auto-space + border flash
 *  3.  Auto-punctuation: 5 s silence → period; 10 s → exclamation
 *  4.  Two-hand badge (shows count from server)
 *  5.  Live FPS counter + WebSocket round-trip latency
 *  6.  Confidence history sparkline (Chart.js)
 *  7.  Sign reference panel (emoji + description via /signs/{label})
 *  8.  Sentence builder: letter concatenation, word-space, backspace
 *  9.  Copy to clipboard
 * 10.  Sentence history log (timestamped, downloadable as .txt, saved to /history)
 * 11.  Spelling correction chips via POST /export/spell
 * 12.  N-gram re-ranked suggestions via POST /export/ngram
 * 13.  Audio export: POST /export/audio → MP3 download
 * 14.  Browser TTS (Web Speech API, toggle)
 * 15.  Sign dictionary grid with active highlight
 * 16.  Admin: dataset download + model training with live log polling
 * 17.  Dark / light theme toggle (persisted in localStorage)
 * 18.  Font size controls (sm / md / lg / xl, persisted in localStorage)
 * 19.  Front / back camera selector (mobile)
 * 20.  Keyboard shortcuts panel (? key)
 * 21.  Quiz mode: random sign → user performs → streak + score
 * 22.  Tutorial mode: step-through all 51 signs with descriptions
 * 23.  Prediction streak counter
 * 24.  PWA service worker registration
 */

'use strict';

// ── Constants ─────────────────────────────────────────────────────────────────
const API_BASE            = window.location.origin;
const WS_URL              = `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/stream`;
const CONF_HISTORY_LEN    = 40;
const SENTENCE_DEBOUNCE_MS = 1400;
const TTS_DEBOUNCE_MS      = 2000;
const AUTO_PERIOD_MS       = 5000;   // 5 s silence → period
const AUTO_EXCL_MS         = 10000;  // 10 s silence → exclamation
const QUIZ_FRAMES_NEEDED   = 10;     // ~1 s at 10 FPS to confirm sign
const TUTORIAL_FRAMES_NEEDED = 15;   // ~1.5 s at 10 FPS

const FONT_LEVELS = ['sm', 'md', 'lg', 'xl'];

// ── All supported signs ───────────────────────────────────────────────────────
const ALL_LABELS = [
  'A','B','C','D','E','F','G','H','I','J','K','L','M',
  'N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
  '0','1','2','3','4','5','6','7','8','9',
  'Hello','ThankYou','Please','Sorry','Yes','No',
  'ILoveYou','Good','Bad','Help','More','Stop','Eat','Drink','Where',
];

// ── DOM References ────────────────────────────────────────────────────────────
const videoEl          = document.getElementById('videoEl');
const captureCanvas    = document.getElementById('captureCanvas');
const placeholder      = document.getElementById('placeholder');
const startBtn         = document.getElementById('startBtn');
const stopBtn          = document.getElementById('stopBtn');
const flipCamBtn       = document.getElementById('flipCamBtn');
const speakToggle      = document.getElementById('speakToggle');
const clearBtn         = document.getElementById('clearBtn');
const backspaceBtn     = document.getElementById('backspaceBtn');
const copyBtn          = document.getElementById('copyBtn');
const saveHistoryBtn   = document.getElementById('saveHistoryBtn');
const downloadAudioBtn = document.getElementById('downloadAudioBtn');
const spellBtn         = document.getElementById('spellBtn');
const ngramBtn         = document.getElementById('ngramBtn');
const spellArea        = document.getElementById('spellArea');
const spellSuggestions = document.getElementById('spellSuggestions');
const sentenceOutput   = document.getElementById('sentenceOutput');
const predLabel        = document.getElementById('predLabel');
const confFill         = document.getElementById('confFill');
const confPct          = document.getElementById('confPct');
const top3List         = document.getElementById('top3List');
const statusBadge      = document.getElementById('statusBadge');
const statusText       = document.getElementById('statusText');
const handsBadge       = document.getElementById('handsBadge');
const handsCountEl     = document.getElementById('handsCount');
const streakBadge      = document.getElementById('streakBadge');
const boundaryFlash    = document.getElementById('boundaryFlash');
const modelAccuracy    = document.getElementById('modelAccuracy');
const dictGrid         = document.getElementById('dictGrid');
const refEmoji         = document.getElementById('refEmoji');
const refDesc          = document.getElementById('refDesc');
const refCategory      = document.getElementById('refCategory');
const adminLog         = document.getElementById('adminLog');
const fpsLatency       = document.getElementById('fpsLatency');
const historyLog       = document.getElementById('historyLog');
const downloadHistoryBtn = document.getElementById('downloadHistoryBtn');
const clearHistoryBtn  = document.getElementById('clearHistoryBtn');
const themeBtn         = document.getElementById('themeBtn');
const fontSmBtn        = document.getElementById('fontSmBtn');
const fontLgBtn        = document.getElementById('fontLgBtn');
const shortcutsBtn     = document.getElementById('shortcutsBtn');
const shortcutsModal   = document.getElementById('shortcutsModal');
const closeShortcutsBtn = document.getElementById('closeShortcutsBtn');
const quizBtn          = document.getElementById('quizBtn');
const quizPanel        = document.getElementById('quizPanel');
const quizTargetEl     = document.getElementById('quizTarget');
const quizScoreEl      = document.getElementById('quizScore');
const quizStreakEl     = document.getElementById('quizStreak');
const quizBestEl       = document.getElementById('quizBest');
const quizFeedback     = document.getElementById('quizFeedback');
const tutorialBtn      = document.getElementById('tutorialBtn');
const tutorialPanel    = document.getElementById('tutorialPanel');
const tutorialSignEl   = document.getElementById('tutorialSign');
const tutorialDescEl   = document.getElementById('tutorialDesc');
const tutorialFill     = document.getElementById('tutorialFill');
const tutorialStepEl   = document.getElementById('tutorialStep');

// ── State ─────────────────────────────────────────────────────────────────────
let mediaStream       = null;
let ws                = null;
let captureLoop       = null;
let isPaused          = false;
let facingMode        = 'user';       // 'user' = front, 'environment' = back
let lastLabel         = '';
let lastLabelTime     = 0;
let currentSentence   = '';
let letterBuffer      = [];
const refCache        = {};
const confHistory     = new Array(CONF_HISTORY_LEN).fill(0);
const synth           = window.speechSynthesis;
let lastSpoken        = '';
let lastSpokenTime    = 0;

// FPS / latency
let fpsFrameCount     = 0;
let fps               = 0;
let sendTime          = 0;
let lastLatency       = 0;

// Auto-punctuation
let autoPunctTimer    = null;

// Streak
let streak            = 0;
let lastStreakLabel    = '';

// History
let sentenceHistory   = [];

// Quiz
let quizActive        = false;
let quizTarget        = null;
let quizScore         = 0;
let quizStreak        = 0;
let quizBest          = 0;
let quizCorrectFrames = 0;

// Tutorial
let tutorialActive    = false;
let tutorialIdx       = 0;
let tutorialCorrectFrames = 0;

// ── Confidence sparkline chart ────────────────────────────────────────────────
const confChart = new Chart(document.getElementById('confChart'), {
  type: 'line',
  data: {
    labels: new Array(CONF_HISTORY_LEN).fill(''),
    datasets: [{
      data: [...confHistory],
      borderColor: '#6c63ff',
      backgroundColor: 'rgba(108,99,255,.13)',
      borderWidth: 2,
      pointRadius: 0,
      fill: true,
      tension: 0.4,
    }],
  },
  options: {
    animation: false,
    responsive: true,
    maintainAspectRatio: false,
    plugins: { legend: { display: false }, tooltip: { enabled: false } },
    scales: {
      x: { display: false },
      y: { display: false, min: 0, max: 1 },
    },
  },
});

function pushConfidence(val) {
  confHistory.shift();
  confHistory.push(val || 0);
  confChart.data.datasets[0].data = [...confHistory];
  confChart.update('none');
}

// ── FPS counter ───────────────────────────────────────────────────────────────
setInterval(() => {
  fps = fpsFrameCount;
  fpsFrameCount = 0;
  updateFpsDisplay();
}, 1000);

function updateFpsDisplay() {
  const fpsStr = fps > 0 ? `${fps} FPS` : '-- FPS';
  const latStr = lastLatency > 0 ? `${lastLatency}ms` : '--ms';
  fpsLatency.textContent = `${fpsStr} · ${latStr}`;
}

// ── Theme ─────────────────────────────────────────────────────────────────────
function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  themeBtn.textContent = theme === 'dark' ? '🌙' : '☀️';
  localStorage.setItem('slt-theme', theme);
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute('data-theme') || 'dark';
  applyTheme(cur === 'dark' ? 'light' : 'dark');
}

// ── Font size ─────────────────────────────────────────────────────────────────
function currentFontIdx() {
  const cur = document.body.getAttribute('data-font') || 'md';
  return FONT_LEVELS.indexOf(cur);
}

function applyFont(level) {
  document.body.setAttribute('data-font', level);
  localStorage.setItem('slt-font', level);
}

function decreaseFont() {
  const idx = currentFontIdx();
  if (idx > 0) applyFont(FONT_LEVELS[idx - 1]);
}

function increaseFont() {
  const idx = currentFontIdx();
  if (idx < FONT_LEVELS.length - 1) applyFont(FONT_LEVELS[idx + 1]);
}

// ── Initialisation ────────────────────────────────────────────────────────────
window.addEventListener('DOMContentLoaded', () => {
  // Restore theme
  const savedTheme = localStorage.getItem('slt-theme') || 'dark';
  applyTheme(savedTheme);

  // Restore font
  const savedFont = localStorage.getItem('slt-font') || 'md';
  applyFont(savedFont);

  // Build UI
  buildDictGrid();
  fetchModelInfo();

  // Register service worker (PWA)
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.register('/static/sw.js').catch(() => {});
  }
});

// ── Keyboard shortcuts ────────────────────────────────────────────────────────
window.addEventListener('keydown', e => {
  const target = document.activeElement;
  const typing = target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA');
  if (typing) return;

  switch (e.code) {
    case 'Space':
      e.preventDefault();
      if (mediaStream) togglePause();
      break;
    case 'KeyT':
      toggleTheme();
      break;
    case 'KeyC':
      copyToClipboard();
      break;
    case 'KeyS':
      saveToHistory();
      break;
    case 'KeyQ':
      quizActive ? stopQuiz() : startQuiz();
      break;
    case 'KeyU':
      tutorialActive ? stopTutorial() : startTutorial();
      break;
    case 'ArrowLeft':
      backspaceBtn.click();
      break;
    case 'Escape':
      closeAllModals();
      break;
    case 'Slash': // ? (Shift+/)
      if (e.shiftKey) toggleShortcutsModal();
      break;
    case 'Equal': // + / =
      increaseFont();
      break;
    case 'Minus':
      decreaseFont();
      break;
  }
});

// ── Sign dictionary ───────────────────────────────────────────────────────────
function buildDictGrid() {
  ALL_LABELS.forEach(label => {
    const chip = document.createElement('div');
    chip.className   = 'dict-chip';
    chip.textContent = label.length <= 2 ? label : label.slice(0, 3);
    chip.title       = label;
    chip.id          = `chip-${label}`;
    dictGrid.appendChild(chip);
  });
}

function highlightChip(label) {
  document.querySelectorAll('.dict-chip').forEach(c => c.classList.remove('active'));
  document.getElementById(`chip-${label}`)?.classList.add('active');
}

// ── Model info ────────────────────────────────────────────────────────────────
async function fetchModelInfo() {
  try {
    const d = await apiFetch('/model/info');
    modelAccuracy.textContent = d.test_accuracy != null
      ? `Model: ${d.model_type}  |  Accuracy: ${(d.test_accuracy * 100).toFixed(1)}%  |  ${d.n_labels} signs`
      : (d.message || 'Model not trained yet.');
  } catch (_) {
    modelAccuracy.textContent = 'API unreachable.';
  }
}

// ── Sign reference ────────────────────────────────────────────────────────────
async function fetchSignRef(label) {
  if (refCache[label]) { applyRef(refCache[label]); return refCache[label]; }
  try {
    const d = await apiFetch(`/signs/${encodeURIComponent(label)}`);
    refCache[label] = d;
    applyRef(d);
    return d;
  } catch (_) { return null; }
}

function applyRef(d) {
  refEmoji.textContent    = d.emoji || '🤚';
  refDesc.textContent     = d.description || '';
  refCategory.textContent = d.category || '';
}

// ── Camera ────────────────────────────────────────────────────────────────────
async function startCamera() {
  try {
    const constraints = {
      video: {
        width: { ideal: 640 },
        height: { ideal: 480 },
        facingMode,
      },
    };
    mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
    videoEl.srcObject     = mediaStream;
    videoEl.style.display = 'block';
    placeholder.style.display = 'none';
    document.getElementById('videoWrapper').classList.add('active');
    startBtn.disabled = true;
    stopBtn.disabled  = false;
    openWebSocket();
  } catch (err) {
    alert('Camera error: ' + err.message);
  }
}

function stopCamera() {
  clearInterval(captureLoop); captureLoop = null;
  ws?.close(); ws = null;
  mediaStream?.getTracks().forEach(t => t.stop()); mediaStream = null;
  videoEl.style.display = 'none';
  placeholder.style.display = 'flex';
  document.getElementById('videoWrapper').classList.remove('active');
  startBtn.disabled = false;
  stopBtn.disabled  = true;
  handsBadge.classList.remove('visible');
  setStatus('idle', 'Stopped');
  resetPrediction();
  clearAutoPunct();
}

function togglePause() {
  isPaused = !isPaused;
  if (isPaused) {
    clearInterval(captureLoop); captureLoop = null;
    setStatus('idle', 'Paused');
    clearAutoPunct();
  } else {
    startCaptureLoop();
    setStatus('connected', 'Connected');
  }
}

function flipCamera() {
  facingMode = facingMode === 'user' ? 'environment' : 'user';
  if (mediaStream) {
    stopCamera();
    setTimeout(startCamera, 200);
  }
}

// ── WebSocket ─────────────────────────────────────────────────────────────────
function openWebSocket() {
  ws = new WebSocket(WS_URL);
  ws.onopen    = () => { setStatus('connected', 'Connected'); startCaptureLoop(); };
  ws.onmessage = e => {
    lastLatency = Date.now() - sendTime;
    updateFpsDisplay();
    handlePrediction(JSON.parse(e.data));
  };
  ws.onerror   = () => setStatus('error', 'WS Error');
  ws.onclose   = () => {
    setStatus('idle', 'Disconnected');
    clearInterval(captureLoop); captureLoop = null;
    handsBadge.classList.remove('visible');
  };
}

function startCaptureLoop() {
  clearInterval(captureLoop);
  captureLoop = setInterval(captureAndSend, 100); // 10 FPS
}

function captureAndSend() {
  if (!ws || ws.readyState !== WebSocket.OPEN || !videoEl.videoWidth) return;
  fpsFrameCount++;
  sendTime = Date.now();
  const ctx = captureCanvas.getContext('2d');
  captureCanvas.width  = videoEl.videoWidth;
  captureCanvas.height = videoEl.videoHeight;
  ctx.drawImage(videoEl, 0, 0);
  ws.send(captureCanvas.toDataURL('image/jpeg', 0.7).split(',')[1]);
}

// ── Prediction handler ────────────────────────────────────────────────────────
function handlePrediction(data) {
  // Two-hand badge
  if (typeof data.hands_count === 'number') {
    if (data.hands_count > 0) {
      handsCountEl.textContent = data.hands_count;
      handsBadge.classList.add('visible');
    } else {
      handsBadge.classList.remove('visible');
    }
  }

  // Word boundary event
  if (data.word_boundary) {
    insertWordBoundary();
    return;
  }

  if (data.rate_limited || !data.hand_detected) {
    if (!data.hand_detected) resetPrediction('No hand detected');
    return;
  }

  const label = data.smoothed_label || data.label;
  const conf  = data.confidence || 0;
  if (!label) { resetPrediction('Low confidence'); return; }

  // Update UI
  predLabel.textContent = label;
  predLabel.className   = 'prediction-label';
  confFill.style.width  = `${(conf * 100).toFixed(0)}%`;
  confPct.textContent   = `${(conf * 100).toFixed(1)}%`;
  pushConfidence(conf);
  renderTop3(data.top3 || []);
  highlightChip(label);
  fetchSignRef(label);

  // Streak (non-quiz)
  if (!quizActive && !tutorialActive) {
    if (label !== lastStreakLabel) {
      streak++;
      lastStreakLabel = label;
      streakBadge.textContent = `🔥 ${streak}`;
    }
  }

  // Quiz mode check
  if (quizActive) checkQuizAnswer(label);

  // Tutorial mode check
  if (tutorialActive) checkTutorialProgress(label);

  // Sentence builder (debounced)
  const now = Date.now();
  if (label !== lastLabel || now - lastLabelTime > SENTENCE_DEBOUNCE_MS) {
    lastLabel     = label;
    lastLabelTime = now;
    appendToSentence(label);
    resetAutoPunct();
  }

  // Browser TTS
  if (speakToggle.checked) speakBrowser(label);
}

function insertWordBoundary() {
  // Flash border
  boundaryFlash.classList.add('show');
  setTimeout(() => boundaryFlash.classList.remove('show'), 300);

  // Add space if needed
  if (currentSentence && !currentSentence.endsWith(' ')) {
    currentSentence += ' ';
    renderSentence();
  }
  letterBuffer    = [];
  spellArea.style.display = 'none';

  // Reset streak on boundary
  streak          = 0;
  lastStreakLabel = '';
  streakBadge.textContent = '🔥 0';

  resetAutoPunct();
}

function resetPrediction(msg) {
  predLabel.textContent = msg || '—';
  predLabel.className   = 'prediction-label no-hand';
  confFill.style.width  = '0%';
  confPct.textContent   = '—';
  pushConfidence(0);
  top3List.innerHTML    = '';
  document.querySelectorAll('.dict-chip').forEach(c => c.classList.remove('active'));
}

function renderTop3(items) {
  top3List.innerHTML = '';
  items.forEach(item => {
    const row = document.createElement('div');
    row.className = 'top3-item';
    row.innerHTML = `<span class="top3-label">${escapeHtml(item.label)}</span>
                     <span class="top3-conf">${(item.confidence * 100).toFixed(1)}%</span>`;
    top3List.appendChild(row);
  });
}

// ── Sentence builder ──────────────────────────────────────────────────────────
function appendToSentence(label) {
  if (label.length === 1) {
    currentSentence += label;
    letterBuffer.push(label);
  } else {
    if (currentSentence && !currentSentence.endsWith(' ')) currentSentence += ' ';
    currentSentence += label + ' ';
    letterBuffer = [];
  }
  renderSentence();
}

function renderSentence() { sentenceOutput.textContent = currentSentence; }

// ── Auto-punctuation ──────────────────────────────────────────────────────────
function resetAutoPunct() {
  clearAutoPunct();
  autoPunctTimer = setTimeout(() => {
    const text = currentSentence.trimEnd();
    if (text && !'.!?'.includes(text.slice(-1))) {
      currentSentence = text + '. ';
      renderSentence();
    }
    // Schedule exclamation after even longer silence
    autoPunctTimer = setTimeout(() => {
      const t2 = currentSentence.trimEnd();
      if (t2 && t2.endsWith('.')) {
        currentSentence = t2.slice(0, -1) + '! ';
        renderSentence();
      }
    }, AUTO_EXCL_MS - AUTO_PERIOD_MS);
  }, AUTO_PERIOD_MS);
}

function clearAutoPunct() {
  clearTimeout(autoPunctTimer);
  autoPunctTimer = null;
}

// ── Button: Clear ─────────────────────────────────────────────────────────────
clearBtn.addEventListener('click', () => {
  currentSentence = ''; letterBuffer = [];
  renderSentence(); spellArea.style.display = 'none';
  clearAutoPunct();
});

// ── Button: Backspace ─────────────────────────────────────────────────────────
backspaceBtn.addEventListener('click', () => {
  if (!currentSentence) return;
  currentSentence = currentSentence.trimEnd().slice(0, -1);
  if (letterBuffer.length) letterBuffer.pop();
  renderSentence();
});

// ── Button: Copy ──────────────────────────────────────────────────────────────
function copyToClipboard() {
  const text = currentSentence.trim();
  if (!text) return;
  navigator.clipboard?.writeText(text).then(() => {
    const orig = copyBtn.textContent;
    copyBtn.textContent = '✓ Copied!';
    setTimeout(() => { copyBtn.textContent = orig; }, 1500);
  }).catch(() => {
    // Fallback for older browsers
    const ta = document.createElement('textarea');
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    document.body.removeChild(ta);
  });
}
copyBtn.addEventListener('click', copyToClipboard);

// ── Sentence history ──────────────────────────────────────────────────────────
function saveToHistory() {
  const text = currentSentence.trim();
  if (!text) return;
  const ts = new Date().toLocaleTimeString();
  sentenceHistory.push({ text, ts });
  if (sentenceHistory.length > 50) sentenceHistory.shift();
  renderHistory();

  // Also save to API
  apiFetch('/history', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, session_label: '' }),
  }).catch(() => {});
}

function renderHistory() {
  historyLog.innerHTML = '';
  if (!sentenceHistory.length) {
    historyLog.innerHTML = '<div class="history-empty">No sentences saved yet.</div>';
    return;
  }
  [...sentenceHistory].reverse().forEach(item => {
    const div = document.createElement('div');
    div.className = 'history-item';
    div.innerHTML = `<span class="history-ts">${item.ts}</span>
                     <span class="history-text">${escapeHtml(item.text)}</span>`;
    historyLog.appendChild(div);
  });
}

function downloadHistory() {
  if (!sentenceHistory.length) { alert('No history to download.'); return; }
  const lines = sentenceHistory.map(h => `[${h.ts}] ${h.text}`).join('\n');
  const blob  = new Blob([lines], { type: 'text/plain' });
  const a     = document.createElement('a');
  a.href      = URL.createObjectURL(blob);
  a.download  = 'sign_history.txt';
  a.click();
  URL.revokeObjectURL(a.href);
}

saveHistoryBtn.addEventListener('click', saveToHistory);
downloadHistoryBtn.addEventListener('click', downloadHistory);
clearHistoryBtn.addEventListener('click', () => {
  sentenceHistory = [];
  renderHistory();
});

// ── Spell correction ──────────────────────────────────────────────────────────
async function runSpellCorrect(isNgram = false) {
  const parts    = currentSentence.trim().split(' ');
  const lastWord = parts[parts.length - 1];
  if (!lastWord || lastWord.length < 2) { spellArea.style.display = 'none'; return; }

  const endpoint = isNgram ? '/export/ngram' : '/export/spell';
  const body = isNgram
    ? { letters: lastWord.toUpperCase().split(''), n: 5 }
    : { letters: lastWord.toUpperCase().split(''), n_suggestions: 5 };

  try {
    const data = await apiFetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });

    const suggestions = data.suggestions || [];
    if (!suggestions.length) { spellArea.style.display = 'none'; return; }

    spellSuggestions.innerHTML = '';
    suggestions.forEach(s => {
      const chip = document.createElement('div');
      const scoreKey = isNgram ? 'combined_score' : 'score';
      const score    = s[scoreKey] ?? s.similarity ?? 0;
      chip.className   = `spell-chip${isNgram ? ' ngram' : ''}`;
      chip.textContent = `${s.word} (${(score * 100).toFixed(0)}%)`;
      chip.addEventListener('click', () => {
        parts[parts.length - 1] = s.word;
        currentSentence = parts.join(' ') + ' ';
        letterBuffer    = [];
        renderSentence();
        spellArea.style.display = 'none';
      });
      spellSuggestions.appendChild(chip);
    });

    const label = document.querySelector('.spell-label');
    if (label) label.textContent = isNgram
      ? 'N-gram suggestions — click to replace last word:'
      : 'Spell suggestions — click to replace last word:';
    spellArea.style.display = 'block';
  } catch (e) {
    console.error('Suggestion failed:', e);
  }
}

spellBtn.addEventListener('click', () => runSpellCorrect(false));
ngramBtn.addEventListener('click', () => runSpellCorrect(true));

// ── Audio export ──────────────────────────────────────────────────────────────
downloadAudioBtn.addEventListener('click', async () => {
  const text = currentSentence.trim();
  if (!text) { alert('Sentence is empty.'); return; }

  const orig = downloadAudioBtn.textContent;
  downloadAudioBtn.disabled    = true;
  downloadAudioBtn.textContent = '⏳ …';
  try {
    const resp = await fetch(`${API_BASE}/export/audio`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: resp.statusText }));
      alert('Audio export failed: ' + (err.detail || resp.statusText));
      return;
    }
    const blob = await resp.blob();
    const a    = document.createElement('a');
    a.href     = URL.createObjectURL(blob);
    a.download = 'sign_translation.mp3';
    a.click();
    URL.revokeObjectURL(a.href);
  } catch (e) {
    alert('Audio export failed: ' + e.message);
  } finally {
    downloadAudioBtn.disabled    = false;
    downloadAudioBtn.textContent = orig;
  }
});

// ── Browser TTS ───────────────────────────────────────────────────────────────
function speakBrowser(text) {
  const now = Date.now();
  if (text === lastSpoken && now - lastSpokenTime < TTS_DEBOUNCE_MS) return;
  lastSpoken = text; lastSpokenTime = now;
  if (!synth) return;
  synth.cancel();
  const utt  = new SpeechSynthesisUtterance(text);
  utt.rate   = 1.1;
  synth.speak(utt);
}

// ── Theme / Font / Flip / Shortcuts buttons ───────────────────────────────────
themeBtn.addEventListener('click', toggleTheme);
fontSmBtn.addEventListener('click', decreaseFont);
fontLgBtn.addEventListener('click', increaseFont);
flipCamBtn.addEventListener('click', flipCamera);
shortcutsBtn.addEventListener('click', toggleShortcutsModal);
closeShortcutsBtn.addEventListener('click', () => { shortcutsModal.style.display = 'none'; });
shortcutsModal.addEventListener('click', e => {
  if (e.target === shortcutsModal) shortcutsModal.style.display = 'none';
});

function toggleShortcutsModal() {
  shortcutsModal.style.display =
    shortcutsModal.style.display === 'none' ? 'flex' : 'none';
}

function closeAllModals() {
  shortcutsModal.style.display = 'none';
  if (quizActive) stopQuiz();
  if (tutorialActive) stopTutorial();
}

// ── Quiz mode ─────────────────────────────────────────────────────────────────
quizBtn.addEventListener('click', () => {
  if (quizActive) stopQuiz(); else startQuiz();
});

function startQuiz() {
  if (tutorialActive) stopTutorial();
  quizActive      = true;
  quizScore       = 0;
  quizStreak      = 0;
  quizCorrectFrames = 0;
  quizScoreEl.textContent  = '0';
  quizStreakEl.textContent = '0';
  quizBestEl.textContent   = quizBest;
  quizBtn.textContent      = '⏹ Stop Quiz';
  quizPanel.style.display  = 'block';
  showNextQuizSign();
}

function stopQuiz() {
  quizActive              = false;
  quizBtn.textContent     = '🎯 Quiz';
  quizPanel.style.display = 'none';
  quizTarget              = null;
}

function showNextQuizSign() {
  if (!quizActive) return;
  const idx     = Math.floor(Math.random() * ALL_LABELS.length);
  quizTarget    = ALL_LABELS[idx];
  quizTargetEl.textContent  = quizTarget;
  quizFeedback.textContent  = '';
  quizFeedback.style.color  = '';
  quizCorrectFrames         = 0;

  // Pre-fetch the reference so tutorial desc shows
  fetchSignRef(quizTarget);
}

function checkQuizAnswer(predictedLabel) {
  if (!quizActive || !quizTarget) return;
  if (predictedLabel === quizTarget) {
    quizCorrectFrames++;
    if (quizCorrectFrames >= QUIZ_FRAMES_NEEDED) {
      quizScore++;
      quizStreak++;
      if (quizStreak > quizBest) quizBest = quizStreak;
      quizScoreEl.textContent  = quizScore;
      quizStreakEl.textContent = quizStreak;
      quizBestEl.textContent   = quizBest;
      quizFeedback.textContent = '✓ Correct!';
      quizFeedback.style.color = 'var(--accent2)';
      setTimeout(showNextQuizSign, 900);
    }
  } else {
    if (quizCorrectFrames > 0) {
      quizStreak = 0;
      quizStreakEl.textContent = '0';
    }
    quizCorrectFrames = 0;
    if (predictedLabel) {
      quizFeedback.textContent = `Showing: ${predictedLabel}…`;
      quizFeedback.style.color = 'var(--text-dim)';
    }
  }
}

// ── Tutorial mode ─────────────────────────────────────────────────────────────
tutorialBtn.addEventListener('click', () => {
  if (tutorialActive) stopTutorial(); else startTutorial();
});

function startTutorial() {
  if (quizActive) stopQuiz();
  tutorialActive       = true;
  tutorialIdx          = 0;
  tutorialCorrectFrames = 0;
  tutorialBtn.textContent      = '⏹ Stop Tutorial';
  tutorialPanel.style.display  = 'block';
  showTutorialStep();
}

function stopTutorial() {
  tutorialActive               = false;
  tutorialBtn.textContent      = '📚 Tutorial';
  tutorialPanel.style.display  = 'none';
}

function showTutorialStep() {
  if (!tutorialActive) return;
  const label           = ALL_LABELS[tutorialIdx];
  tutorialSignEl.textContent = label;
  tutorialCorrectFrames = 0;

  const pct = Math.round((tutorialIdx / ALL_LABELS.length) * 100);
  tutorialFill.style.width   = `${pct}%`;
  tutorialStepEl.textContent = `${tutorialIdx + 1} / ${ALL_LABELS.length}`;

  // Fetch and show description
  fetchSignRef(label).then(d => {
    if (d && tutorialDescEl) tutorialDescEl.textContent = d.description || '';
  });
}

function checkTutorialProgress(predictedLabel) {
  if (!tutorialActive) return;
  const target = ALL_LABELS[tutorialIdx];
  if (predictedLabel === target) {
    tutorialCorrectFrames++;
    if (tutorialCorrectFrames >= TUTORIAL_FRAMES_NEEDED) {
      tutorialIdx++;
      if (tutorialIdx >= ALL_LABELS.length) {
        tutorialSignEl.textContent = '🎉';
        tutorialDescEl.textContent = 'Tutorial complete! You signed all 51 signs.';
        tutorialFill.style.width   = '100%';
        tutorialStepEl.textContent = `${ALL_LABELS.length} / ${ALL_LABELS.length}`;
        setTimeout(stopTutorial, 3000);
      } else {
        showTutorialStep();
      }
    }
  } else {
    tutorialCorrectFrames = 0;
  }
}

// ── Status ────────────────────────────────────────────────────────────────────
function setStatus(type, text) {
  statusBadge.className  = `status-badge ${type}`;
  statusText.textContent = text;
}

// ── Admin ─────────────────────────────────────────────────────────────────────
async function triggerDownload() {
  adminLog.style.display = 'block';
  adminLog.textContent   = 'Starting dataset download…';
  try {
    const d = await apiFetch('/dataset/download', { method: 'POST' });
    pollJob(`/dataset/status/${d.job_id}`, 'download');
  } catch (e) { adminLog.textContent = 'Error: ' + e.message; }
}

async function triggerTrain() {
  adminLog.style.display = 'block';
  adminLog.textContent   = 'Starting training pipeline…';
  try {
    const d = await apiFetch('/train', { method: 'POST' });
    pollJob(`/train/status/${d.job_id}`, 'training');
  } catch (e) { adminLog.textContent = 'Error: ' + e.message; }
}

function pollJob(path, label) {
  const id = setInterval(async () => {
    try {
      const d = await apiFetch(path);
      adminLog.textContent =
        `[${label}] ${d.status} stage=${d.stage || '-'}\n` +
        (d.output_lines || []).slice(-5).join('\n');
      adminLog.scrollTop = adminLog.scrollHeight;
      if (d.status === 'done' || d.status === 'failed') {
        clearInterval(id);
        if (d.status === 'done') fetchModelInfo();
      }
    } catch (_) { clearInterval(id); }
  }, 2000);
}

// ── Utility ───────────────────────────────────────────────────────────────────
async function apiFetch(path, opts = {}) {
  const r = await fetch(`${API_BASE}${path}`, opts);
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
  return r.json();
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

// ── Wire main buttons ─────────────────────────────────────────────────────────
startBtn.addEventListener('click', startCamera);
stopBtn.addEventListener('click',  stopCamera);
document.getElementById('downloadBtn').addEventListener('click', triggerDownload);
document.getElementById('trainBtn').addEventListener('click',    triggerTrain);
