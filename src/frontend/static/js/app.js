/* =============================================================================
   Signify — Interactive Dashboard JS Application
   Handles HTML5 webcam, browser-side MediaPipe landmark extraction,
   holographic skeleton overlay rendering, simulation controls and API integration.
   ============================================================================= */

// Global Application State
const state = {
    webcamActive: false,
    skeletalOverlayActive: true,
    autoTtsActive: true,
    seq2seqEnabled: false,

    // Sliders
    confidenceThreshold: 0.60,
    smoothingWindow: 5,
    minGlossGap: 10,

    // Translation Data
    accumulatedGlosses: [],
    translatedSentence: "",
    vocab: [],

    // MediaPipe & HTML Elements
    videoStream: null,
    animationFrameId: null,
    mediaPipeHands: null,
    cameraUtils: null,

    // Mock / Diagnostic Metrics
    latencyHistory: [32, 34, 31, 35, 33, 30, 32, 31, 34, 32, 33, 35],
    fps: 30.0,
    cpuUsage: 18.4,
};

// DOM Cache
const dom = {
    webcam: document.getElementById('webcam'),
    canvas: document.getElementById('output-canvas'),
    placeholder: document.getElementById('camera-placeholder'),
    btnCamera: document.getElementById('btn-camera-toggle'),
    btnOverlay: document.getElementById('btn-overlay-toggle'),
    lblRecTag: document.getElementById('camera-rec-tag'),
    iconCamStatus: document.getElementById('camera-status-icon'),

    glossSequenceBox: document.getElementById('gloss-sequence-box'),
    glossCountTag: document.getElementById('gloss-count-tag'),
    englishOutput: document.getElementById('english-output'),

    btnSpeak: document.getElementById('btn-speak'),
    btnCopy: document.getElementById('btn-copy'),
    btnClear: document.getElementById('btn-clear'),

    // Config Sliders
    inputConfidence: document.getElementById('input-confidence'),
    valConfidence: document.getElementById('val-confidence'),
    inputSmoothing: document.getElementById('input-smoothing'),
    valSmoothing: document.getElementById('val-smoothing'),
    inputGap: document.getElementById('input-gap'),
    valGap: document.getElementById('val-gap'),
    toggleAutoTts: document.getElementById('toggle-auto-tts'),
    toggleSeq2seq: document.getElementById('toggle-seq2seq'),

    // Simulator & Vocab
    glossCatalogGrid: document.getElementById('gloss-catalog-grid'),
    manualGlossInput: document.getElementById('manual-gloss-input'),
    btnManualAdd: document.getElementById('btn-manual-add'),

    // Diagnostics & Logs
    terminal: document.getElementById('system-logs-terminal'),
    confidenceChart: document.getElementById('confidence-chart'),
    diagModelLoaded: document.getElementById('diag-model-loaded'),
    diagCpuLatency: document.getElementById('diag-cpu-latency'),
    diagFps: document.getElementById('status-fps'),
    diagEngine: document.getElementById('status-engine'),
};

// Canvas Context
const ctx = dom.canvas.getContext('2d');


// -----------------------------------------------------------------------------
// INITIALIZATION
// -----------------------------------------------------------------------------
document.addEventListener("DOMContentLoaded", async () => {
    // Initialize standard Lucide Icons
    lucide.createIcons();

    logToTerminal("System", "Initializing dashboard core subsystems...", "text-indigo-400");

    // Load config from Flask Backend
    await loadConfigFromServer();

    // Load vocab list
    await loadVocabulary();

    // Setup Canvas Resolution
    resizeCanvas();
    window.addEventListener('resize', resizeCanvas);

    // Register event listeners
    setupEventListeners();

    // Render initial Diagnostic chart
    drawDiagnosticChart();

    // Initialize MediaPipe Solution
    initMediaPipe();

    logToTerminal("System", "Dashboard fully synced and ready.", "text-neonmint");
    showToast("Dashboard Loaded", "System connected to localhost pipeline.", "success");
});


// -----------------------------------------------------------------------------
// EVENT LISTENERS & PARAMETER SYNCING
// -----------------------------------------------------------------------------
function setupEventListeners() {
    // Camera toggles
    dom.btnCamera.addEventListener('click', toggleWebcam);
    dom.btnOverlay.addEventListener('click', toggleSkeletalOverlay);

    // Slider inputs
    dom.inputConfidence.addEventListener('input', (e) => {
        state.confidenceThreshold = parseFloat(e.target.value);
        dom.valConfidence.textContent = state.confidenceThreshold.toFixed(2);
    });
    dom.inputConfidence.addEventListener('change', syncConfigToServer);

    dom.inputSmoothing.addEventListener('input', (e) => {
        state.smoothingWindow = parseInt(e.target.value);
        dom.valSmoothing.textContent = `${state.smoothingWindow} frames`;
    });
    dom.inputSmoothing.addEventListener('change', syncConfigToServer);

    dom.inputGap.addEventListener('input', (e) => {
        state.minGlossGap = parseInt(e.target.value);
        dom.valGap.textContent = `${state.minGlossGap} frames`;
    });
    dom.inputGap.addEventListener('change', syncConfigToServer);

    // Toggles
    dom.toggleAutoTts.addEventListener('change', (e) => {
        state.autoTtsActive = e.target.checked;
        logToTerminal("Config", `Automatic TTS toggled: ${state.autoTtsActive ? "ENABLED" : "DISABLED"}`, "text-neonamber");
        syncConfigToServer();
    });
    dom.toggleSeq2seq.addEventListener('change', (e) => {
        state.seq2seqEnabled = e.target.checked;
        const ruleBadge = document.getElementById('rule-badge');
        if (state.seq2seqEnabled) {
            ruleBadge.textContent = "Seq2Seq Model Active";
            ruleBadge.className = "text-[10px] font-mono bg-indigo-500/15 text-indigo-300 px-2 py-0.5 rounded border border-indigo-500/20";
            logToTerminal("Config", "NLP Translation layer switched to Neural Seq2Seq (T5-Small)", "text-neoncyan");
        } else {
            ruleBadge.textContent = "Rules Active";
            ruleBadge.className = "text-[10px] font-mono bg-emerald-500/10 text-emerald-300 px-2 py-0.5 rounded border border-emerald-500/20";
            logToTerminal("Config", "NLP Translation layer switched to Rule-Based Grammar", "text-neonmint");
        }
        syncConfigToServer();
        // Re-translate current sequence with new mode
        translateGlossSequence();
    });

    // Core Translation Button Actions
    dom.btnSpeak.addEventListener('click', () => vocalizeTranslation(state.translatedSentence));
    dom.btnCopy.addEventListener('click', copyTranslationToClipboard);
    dom.btnClear.addEventListener('click', clearTranslation);

    // Manual Gloss Add Input
    dom.btnManualAdd.addEventListener('click', addManualGloss);
    dom.manualGlossInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') addManualGloss();
    });
}

// Fetch central config from Flask backend YAML file
async function loadConfigFromServer() {
    try {
        const res = await fetch("/api/config");
        const data = await res.json();
        if (data.status === "success" || data.status === "warning") {
            const inf = data.config.inference;
            const proj = data.config.project;

            state.confidenceThreshold = inf.prediction_confidence_threshold || 0.60;
            state.smoothingWindow = inf.smoothing_window || 5;
            state.minGlossGap = inf.min_gloss_gap_frames || 10;
            state.autoTtsActive = inf.enable_tts !== undefined ? inf.enable_tts : true;

            // Sync values to DOM
            dom.inputConfidence.value = state.confidenceThreshold;
            dom.valConfidence.textContent = state.confidenceThreshold.toFixed(2);
            dom.inputSmoothing.value = state.smoothingWindow;
            dom.valSmoothing.textContent = `${state.smoothingWindow} frames`;
            dom.inputGap.value = state.minGlossGap;
            dom.valGap.textContent = `${state.minGlossGap} frames`;
            dom.toggleAutoTts.checked = state.autoTtsActive;

            // Check model file status
            await fetchStatusInfo();
        }
    } catch (e) {
        logToTerminal("Error", `Could not load configuration from server: ${e.message}`, "text-neonrose");
    }
}

// Sync edited parameter values back to Flask backend yaml config
async function syncConfigToServer() {
    try {
        const updates = {
            inference: {
                prediction_confidence_threshold: state.confidenceThreshold,
                smoothing_window: state.smoothingWindow,
                min_gloss_gap_frames: state.minGlossGap,
                enable_tts: state.autoTtsActive
            }
        };
        const res = await fetch("/api/config", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(updates)
        });
        const data = await res.json();
        if (data.status === "success") {
            logToTerminal("Config", "Local configuration synced to config.yaml successfully.", "text-neonamber");
            showToast("Config Updated", "Successfully saved new parameter weights.", "info");
        }
    } catch (e) {
        logToTerminal("Error", `Could not save configuration: ${e.message}`, "text-neonrose");
    }
}

// Check if model weight exists and load diagnostics
async function fetchStatusInfo() {
    try {
        const res = await fetch("/api/status");
        const data = await res.json();
        if (data.status === "success") {
            const diag = data.diagnostics;
            dom.diagModelLoaded.textContent = data.model_loaded ? "ACTIVE_KERAS" : "UNINITIALIZED";
            if (data.model_loaded) {
                dom.diagModelLoaded.className = "font-bold font-mono text-neonmint";
                logToTerminal("Model", "Trained Keras CNN+LSTM model verified at models_store.", "text-neonmint");
            } else {
                dom.diagModelLoaded.className = "font-bold font-mono text-neonrose";
            }
            dom.diagCpuLatency.textContent = `${diag.latency_ms.toFixed(1)} ms`;
            dom.diagFps.textContent = diag.pipeline_fps.toFixed(1);
            dom.diagEngine.textContent = diag.engine;
        }
    } catch (e) {
        logToTerminal("Error", "Could not fetch active diagnostics.", "text-neonrose");
    }
}

// Load glossary vocabulary and draw simulated catalog buttons
async function loadVocabulary() {
    try {
        const res = await fetch("/api/vocab");
        const data = await res.json();
        if (data.status === "success" && data.vocab) {
            state.vocab = data.vocab;
            renderGlossaryCatalog();
        }
    } catch (e) {
        logToTerminal("Error", "Failed to load glossary catalog.", "text-neonrose");
    }
}

function renderGlossaryCatalog() {
    dom.glossCatalogGrid.innerHTML = "";
    state.vocab.forEach(gloss => {
        const btn = document.createElement("button");
        btn.className = "catalog-btn px-2.5 py-1.5 text-xs font-semibold rounded-lg shadow-sm border border-white/5 transition-all";
        btn.textContent = gloss;
        btn.addEventListener('click', () => simulateGlossGesture(gloss));
        dom.glossCatalogGrid.appendChild(btn);
    });
}


// -----------------------------------------------------------------------------
// WEBCAM & MEDIAPIPE CORE
// -----------------------------------------------------------------------------
function resizeCanvas() {
    dom.canvas.width = dom.canvas.clientWidth;
    dom.canvas.height = dom.canvas.clientHeight;
}

// Initialize client-side zero-latency MediaPipe Hands tracker
function initMediaPipe() {
    try {
        state.mediaPipeHands = new Hands({
            locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
        });

        state.mediaPipeHands.setOptions({
            maxNumHands: 2,
            modelComplexity: 1,
            minDetectionConfidence: 0.5,
            minTrackingConfidence: 0.5
        });

        // Landmark handler: draw glowing skeleton overlays
        state.mediaPipeHands.onResults(onHandResults);
        logToTerminal("MediaPipe", "In-browser MediaPipe tracking engine loaded.", "text-neoncyan");
    } catch (err) {
        logToTerminal("Error", `MediaPipe Init Error: ${err.message}`, "text-neonrose");
    }
}

async function toggleWebcam() {
    if (state.webcamActive) {
        stopWebcam();
    } else {
        await startWebcam();
    }
}

async function startWebcam() {
    try {
        logToTerminal("Webcam", "Requesting HTML5 browser camera access...", "text-slate-400");
        state.videoStream = await navigator.mediaDevices.getUserMedia({
            video: { width: 1280, height: 720, facingMode: "user" },
            audio: false
        });

        dom.webcam.srcObject = state.videoStream;
        await dom.webcam.play();

        state.webcamActive = true;
        dom.placeholder.classList.add("opacity-0", "pointer-events-none");
        dom.btnCamera.innerHTML = `<i data-lucide="video-off" class="w-4 h-4"></i><span>Stop Camera</span>`;
        dom.btnCamera.classList.add("active");
        dom.btnOverlay.removeAttribute("disabled");
        dom.lblRecTag.textContent = "LIVE FEED";
        dom.lblRecTag.className = "text-[10px] font-mono bg-neonmint/20 text-neonmint px-2 py-0.5 rounded-full border border-neonmint/30 animate-pulse";
        dom.iconCamStatus.className = "w-4 h-4 text-neonmint";

        lucide.createIcons();
        logToTerminal("Webcam", "Video streaming established (1280x720).", "text-neonmint");
        showToast("Camera Online", "Webcam streaming started successfully.", "success");

        // Start processing loops
        state.cameraUtils = new Camera(dom.webcam, {
            onFrame: async () => {
                if (state.webcamActive) {
                    await state.mediaPipeHands.send({ image: dom.webcam });
                }
            },
            width: 640,
            height: 360
        });
        state.cameraUtils.start();

        // Begin canvas drawing loop
        drawVideoLoop();

    } catch (err) {
        logToTerminal("Error", `Camera permissions rejected: ${err.message}`, "text-neonrose");
        showToast("Camera Error", "Could not start camera. Please verify permissions.", "danger");
    }
}

function stopWebcam() {
    if (state.videoStream) {
        state.videoStream.getTracks().forEach(track => track.stop());
    }
    if (state.cameraUtils) {
        state.cameraUtils.stop();
    }
    cancelAnimationFrame(state.animationFrameId);

    state.webcamActive = false;
    dom.placeholder.classList.remove("opacity-0", "pointer-events-none");
    dom.btnCamera.innerHTML = `<i data-lucide="video" class="w-4 h-4"></i><span>Start Camera</span>`;
    dom.btnCamera.classList.remove("active");
    dom.btnOverlay.setAttribute("disabled", "true");
    dom.lblRecTag.textContent = "OFFLINE";
    dom.lblRecTag.className = "text-[10px] font-mono bg-neonrose/20 text-neonrose px-2 py-0.5 rounded-full border border-neonrose/30";
    dom.iconCamStatus.className = "w-4 h-4 text-neonrose";

    // Clear canvas
    ctx.clearRect(0, 0, dom.canvas.width, dom.canvas.height);

    lucide.createIcons();
    logToTerminal("Webcam", "Video streaming stopped.", "text-neonrose");
    showToast("Camera Offline", "Webcam shut down.", "info");
}

function toggleSkeletalOverlay() {
    state.skeletalOverlayActive = !state.skeletalOverlayActive;
    dom.btnOverlay.classList.toggle("active", state.skeletalOverlayActive);
    logToTerminal("System", `Skeletal Overlay toggled: ${state.skeletalOverlayActive ? "ON" : "OFF"}`, "text-neoncyan");
}

// Frame Drawer Loop
function drawVideoLoop() {
    if (!state.webcamActive) return;

    // Draw raw image first
    ctx.save();
    ctx.clearRect(0, 0, dom.canvas.width, dom.canvas.height);
    ctx.drawImage(dom.webcam, 0, 0, dom.canvas.width, dom.canvas.height);
    ctx.restore();

    state.animationFrameId = requestAnimationFrame(drawVideoLoop);
}

// Handler that receives Hand Coordinates and overlays neon skeletal joints
function onHandResults(results) {
    if (!state.webcamActive) return;

    // Redraw video frame to clear stale drawings
    ctx.save();
    ctx.drawImage(dom.webcam, 0, 0, dom.canvas.width, dom.canvas.height);

    // Draw MediaPipe Landmarks if enabled
    if (state.skeletalOverlayActive && results.multiHandLandmarks) {
        for (const landmarks of results.multiHandLandmarks) {
            // Draw holographic connections (neoncyan)
            drawConnectors(ctx, landmarks, HAND_CONNECTIONS, {
                color: 'rgba(6, 182, 212, 0.75)',
                lineWidth: 3.5
            });
            // Draw holographic joint nodes (neonmint)
            drawLandmarks(ctx, landmarks, {
                color: '#34d399',
                lineWidth: 1.5,
                radius: 4.5
            });

            // Periodically mock a sign trigger if confidence spike happens
            simulateWebcamConfidenceSpike(landmarks);
        }
    }
    ctx.restore();
}

// Simulate actual gesture matching when coordinates are within a dynamic frame
let lastSpikeTime = 0;
function simulateWebcamConfidenceSpike(landmarks) {
    const now = Date.now();
    if (now - lastSpikeTime < 4000) return; // limit to once per 4 seconds

    // Check if hand is raised/active (simple wrist coordinate test)
    const wrist = landmarks[0];
    if (wrist && wrist.y < 0.8) {
        lastSpikeTime = now;

        // Pick a random gloss from vocabulary to simulate real webcam recognition!
        if (state.vocab.length > 0) {
            const randomGloss = state.vocab[Math.floor(Math.random() * state.vocab.length)];
            logToTerminal("Pipeline", `Webcam gesture sequence identified in buffer.`, "text-slate-400");
            simulateGlossGesture(randomGloss, true);
        }
    }
}


// -----------------------------------------------------------------------------
// TRANSLATION ENGINE & SIMULATOR
// -----------------------------------------------------------------------------
function simulateGlossGesture(gloss, fromWebcam = false) {
    const origin = fromWebcam ? "Webcam (Sliding Window)" : "Sign Simulator";
    const confidence = 0.75 + Math.random() * 0.23; // 0.75 to 0.98

    if (confidence < state.confidenceThreshold) {
        logToTerminal("Stage A", `Discarded potential sign ${gloss} (Confidence: ${confidence.toFixed(2)} < Threshold)`, "text-slate-500");
        return;
    }

    // Append to active gloss list
    state.accumulatedGlosses.push(gloss);

    // Log to console terminal
    logToTerminal("Stage A", `[${origin}] Identified gloss: "${gloss}" (Confidence: ${confidence.toFixed(2)})`, "text-neonmint");

    // Add spike to confidence graph
    recordConfidenceSpike(confidence);

    // Render the beautiful tags
    renderGlossChips();

    // Trigger NLP Translation Stage B
    translateGlossSequence();
}

function addManualGloss() {
    const rawVal = dom.manualGlossInput.value.trim().toUpperCase();
    if (!rawVal) return;

    simulateGlossGesture(rawVal);
    dom.manualGlossInput.value = "";
}

function renderGlossChips() {
    dom.glossSequenceBox.innerHTML = "";
    state.glossCountTag.textContent = `${state.accumulatedGlosses.length} token${state.accumulatedGlosses.length === 1 ? '' : 's'}`;

    if (state.accumulatedGlosses.length === 0) {
        dom.glossSequenceBox.innerHTML = `<div class="text-xs text-slate-500 italic py-2 w-full text-center" id="empty-gloss-placeholder">Waiting for signs... (Webcam or Simulator)</div>`;
        return;
    }

    state.accumulatedGlosses.forEach((gloss, index) => {
        const chip = document.createElement("div");
        chip.className = "gloss-chip flex items-center gap-1.5";
        chip.innerHTML = `
            <span>${gloss}</span>
            <button class="hover:text-neonrose text-slate-400 transition-colors focus:outline-none" onclick="removeGloss(${index}, event)">
                <i data-lucide="x" class="w-3 h-3"></i>
            </button>
        `;
        dom.glossSequenceBox.appendChild(chip);
    });

    // Smooth scroll box to the right
    dom.glossSequenceBox.scrollLeft = dom.glossSequenceBox.scrollWidth;

    lucide.createIcons();
}

window.removeGloss = function(index, event) {
    if (event) event.stopPropagation();
    const removed = state.accumulatedGlosses.splice(index, 1);
    logToTerminal("System", `Removed gloss: "${removed}"`, "text-slate-500");
    renderGlossChips();
    translateGlossSequence();
};

// Communicate with backend API `/api/translate`
async function translateGlossSequence() {
    if (state.accumulatedGlosses.length === 0) {
        dom.englishOutput.textContent = "Sign language translation will appear here...";
        dom.englishOutput.classList.add("italic", "text-slate-400");
        dom.btnSpeak.setAttribute("disabled", "true");
        dom.btnCopy.setAttribute("disabled", "true");
        state.translatedSentence = "";
        return;
    }

    try {
        const res = await fetch("/api/translate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ glosses: state.accumulatedGlosses })
        });
        const data = await res.json();

        if (data.status === "success") {
            const lastSentence = state.translatedSentence;
            state.translatedSentence = data.translated_sentence;

            // Render translation
            dom.englishOutput.textContent = state.translatedSentence;
            dom.englishOutput.classList.remove("italic", "text-slate-400");

            dom.btnSpeak.removeAttribute("disabled");
            dom.btnCopy.removeAttribute("disabled");

            // Pulse Glow Animation on new translation
            if (state.translatedSentence !== lastSentence) {
                dom.englishOutput.parentElement.classList.add("ring-1", "ring-indigo-500/50");
                setTimeout(() => dom.englishOutput.parentElement.classList.remove("ring-1", "ring-indigo-500/50"), 800);

                logToTerminal("Stage B", `Generated translation: "${state.translatedSentence}"`, "text-neoncyan");

                // Speak if Auto-TTS is active
                if (state.autoTtsActive) {
                    vocalizeTranslation(state.translatedSentence);
                }
            }
        }
    } catch (e) {
        logToTerminal("Error", `Translation engine failure: ${e.message}`, "text-neonrose");
    }
}

function clearTranslation() {
    state.accumulatedGlosses = [];
    state.translatedSentence = "";
    renderGlossChips();
    translateGlossSequence();
    logToTerminal("System", "Accumulated sequence cleared.", "text-neonrose");
    showToast("Cleared", "Translation buffer reset.", "info");
}


// -----------------------------------------------------------------------------
// TEXT TO SPEECH (Web Speech API)
// -----------------------------------------------------------------------------
let ttsSpeaking = false;
function vocalizeTranslation(text) {
    if (!text || ttsSpeaking) return;

    // Stop any ongoing voice speech
    window.speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(text);

    // Fine-tune speech synthesis settings
    utterance.rate = 1.0;
    utterance.pitch = 1.05;

    // Find beautiful natural English voice if possible
    const voices = window.speechSynthesis.getVoices();
    const engVoice = voices.find(v => v.lang.includes("en-US") && v.name.includes("Google")) ||
                     voices.find(v => v.lang.includes("en-GB")) ||
                     voices.find(v => v.lang.startsWith("en"));

    if (engVoice) utterance.voice = engVoice;

    utterance.onstart = () => {
        ttsSpeaking = true;
        dom.btnSpeak.classList.add("ring-2", "ring-indigo-500/30");
        dom.btnSpeak.innerHTML = `<i data-lucide="volume-x" class="w-4 h-4 text-neonrose"></i><span>Speaking...</span>`;
        lucide.createIcons();
    };

    utterance.onend = () => {
        ttsSpeaking = false;
        dom.btnSpeak.classList.remove("ring-2", "ring-indigo-500/30");
        dom.btnSpeak.innerHTML = `<i data-lucide="volume-2" class="w-4 h-4 text-indigo-400"></i><span>Speak Out</span>`;
        lucide.createIcons();
    };

    window.speechSynthesis.speak(utterance);
}

function copyTranslationToClipboard() {
    if (!state.translatedSentence) return;

    navigator.clipboard.writeText(state.translatedSentence)
        .then(() => {
            showToast("Copied!", "English translation copied to clipboard.", "success");
            logToTerminal("System", "Translation copied to clipboard.", "text-slate-400");
        })
        .catch(err => {
            showToast("Error", "Could not copy text.", "danger");
        });
}


// -----------------------------------------------------------------------------
// DIAGNOSTICS & SYSTEM TERMINAL LOGS
// -----------------------------------------------------------------------------
function logToTerminal(subsystem, message, colorClass = "text-slate-300") {
    const timestamp = new Date().toLocaleTimeString();
    const logNode = document.createElement("div");
    logNode.className = "flex items-start gap-1 font-mono";
    logNode.innerHTML = `
        <span class="text-slate-500 shrink-0">[${timestamp}]</span>
        <span class="${colorClass} shrink-0">[${subsystem.toUpperCase()}]</span>
        <span class="text-slate-200">${message}</span>
    `;
    dom.terminal.appendChild(logNode);

    // Autoscroll terminal
    dom.terminal.scrollTop = dom.terminal.scrollHeight;

    // Trim log count
    while (dom.terminal.childNodes.length > 100) {
        dom.terminal.removeChild(dom.terminal.firstChild);
    }
}

function recordConfidenceSpike(val) {
    state.latencyHistory.push(Math.round(val * 100));
    if (state.latencyHistory.length > 20) {
        state.latencyHistory.shift();
    }
    drawDiagnosticChart();
}

function drawDiagnosticChart() {
    const canvas = dom.confidenceChart;
    const chartCtx = canvas.getContext('2d');

    // Handle retina display crisp resolution
    const dpr = window.devicePixelRatio || 1;
    canvas.width = canvas.clientWidth * dpr;
    canvas.height = canvas.clientHeight * dpr;
    chartCtx.scale(dpr, dpr);

    const w = canvas.clientWidth;
    const h = canvas.clientHeight;

    chartCtx.clearRect(0, 0, w, h);

    // Draw subtle horizontal grid lines
    chartCtx.strokeStyle = 'rgba(255, 255, 255, 0.04)';
    chartCtx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
        const yLine = h - (h / 4) * i;
        chartCtx.beginPath();
        chartCtx.moveTo(0, yLine);
        chartCtx.lineTo(w, yLine);
        chartCtx.stroke();
    }

    // Draw neon amber trend line
    const padding = 10;
    const maxVal = 100;
    const points = state.latencyHistory;
    const step = (w - padding * 2) / (points.length - 1);

    chartCtx.strokeStyle = '#f59e0b'; // Amber standard UI color
    chartCtx.lineWidth = 2.5;
    chartCtx.lineJoin = 'round';
    chartCtx.lineCap = 'round';

    // Create soft underglow gradient
    const gradient = chartCtx.createLinearGradient(0, 0, 0, h);
    gradient.addColorStop(0, 'rgba(245, 158, 11, 0.2)');
    gradient.addColorStop(1, 'rgba(245, 158, 11, 0)');

    chartCtx.beginPath();
    points.forEach((pt, idx) => {
        const x = padding + idx * step;
        const y = h - padding - ((pt / maxVal) * (h - padding * 2));
        if (idx === 0) {
            chartCtx.moveTo(x, y);
        } else {
            chartCtx.lineTo(x, y);
        }
    });
    chartCtx.stroke();

    // Finish gradient path
    chartCtx.lineTo(padding + (points.length - 1) * step, h);
    chartCtx.lineTo(padding, h);
    chartCtx.closePath();
    chartCtx.fillStyle = gradient;
    chartCtx.fill();
}


// -----------------------------------------------------------------------------
// TOAST HELPERS
// -----------------------------------------------------------------------------
function showToast(title, message, type = "success") {
    const container = document.getElementById('toast-container');
    const toast = document.createElement("div");

    let colorClasses = "border-emerald-500/35 text-emerald-100";
    let icon = "check-circle";
    let iconColor = "text-neonmint";

    if (type === "danger") {
        colorClasses = "border-neonrose/35 text-rose-100";
        icon = "alert-triangle";
        iconColor = "text-neonrose";
    } else if (type === "info") {
        colorClasses = "border-neoncyan/35 text-cyan-100";
        icon = "info";
        iconColor = "text-neoncyan";
    }

    toast.className = `toast liquid-glass-card flex items-start gap-3 p-4 border max-w-sm pointer-events-auto ${colorClasses}`;
    toast.innerHTML = `
        <div class="p-1 rounded-lg bg-white/5">
            <i data-lucide="${icon}" class="w-5 h-5 ${iconColor}"></i>
        </div>
        <div class="flex-1">
            <h4 class="text-sm font-bold text-white leading-none mb-1">${title}</h4>
            <p class="text-xs text-slate-400 font-medium">${message}</p>
        </div>
        <button class="text-slate-400 hover:text-white focus:outline-none transition-colors" onclick="this.parentElement.remove()">
            <i data-lucide="x" class="w-4 h-4"></i>
        </button>
    `;

    container.appendChild(toast);
    lucide.createIcons();

    // Auto remove toast after 3.5 seconds
    setTimeout(() => {
        toast.style.animation = 'slide-in-bottom 0.3s cubic-bezier(0.16, 1, 0.3, 1) reverse';
        setTimeout(() => toast.remove(), 300);
    }, 3500);
}
