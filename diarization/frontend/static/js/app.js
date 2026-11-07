/**
 * app.js — mic capture + resample to 16kHz mono float32 + stream over WS.
 *
 * Mic constraints, per today's validated live testing:
 *   - echoCancellation: false, noiseSuppression: false -- keep two voices
 *     acoustically distinct; both would blur voice characteristics.
 *   - autoGainControl: true -- confirmed to help reduce turn-to-turn
 *     loudness variance that was causing phantom extra speaker IDs on raw
 *     mic audio (Speaker 5/6/7 for a 2-person conversation before this fix).
 *   Do not flip these without re-running the same live test used to find
 *   this combination.
 */

const statusEl = document.getElementById("status");
const timerEl = document.getElementById("recordingTimer");

const connectBtn = document.getElementById("connectBtn");
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const disconnectBtn = document.getElementById("disconnectBtn");

const turnsEl = document.getElementById("turns");

let ws = null;
let audioCtx = null;
let stream = null;
let processorNode = null;

let recordingSeconds = 0;
let timerInterval = null;

const speakerColors = {};
const palette = [
  "#4caf50",
  "#2196f3",
  "#ff9800",
  "#e91e63",
  "#9c27b0",
  "#00bcd4"
];

function colorFor(speaker) {
  if (!(speaker in speakerColors)) {
    speakerColors[speaker] =
      palette[Object.keys(speakerColors).length % palette.length];
  }
  return speakerColors[speaker];
}

function setStatus(text) {
  statusEl.textContent = "Status: " + text;
}

function startTimer() {

  if (timerInterval) return;

  timerInterval = setInterval(() => {

    recordingSeconds++;

    const min = Math.floor(recordingSeconds / 60);
    const sec = recordingSeconds % 60;

    timerEl.textContent =
      "Recording Time: "
      + String(min).padStart(2, "0")
      + ":"
      + String(sec).padStart(2, "0");

  }, 1000);

}

function stopTimer() {

  if (timerInterval) {

    clearInterval(timerInterval);

    timerInterval = null;

  }

}

function resetTimer() {

  stopTimer();

  recordingSeconds = 0;

  timerEl.textContent = "Recording Time: 00:00";

}

connectBtn.onclick = () => {

  const proto = location.protocol === "https:" ? "wss" : "ws";

  ws = new WebSocket(`${proto}://${location.host}/ws`);

  ws.binaryType = "arraybuffer";

  ws.onopen = () => {

    setStatus("Connected");

    connectBtn.disabled = true;

    disconnectBtn.disabled = false;

  };

  ws.onclose = () => {

  resetTimer();

  setStatus("Disconnected");

  connectBtn.disabled = false;

  disconnectBtn.disabled = true;

  startBtn.disabled = true;

  stopBtn.disabled = true;

};

  ws.onerror = () => {

    setStatus("Error");

  };

  ws.onmessage = (evt) => {

    const msg = JSON.parse(evt.data);

    if (msg.type === "status" && msg.status === "ready") {

      setStatus("Ready");

      startBtn.disabled = false;

    }

    else if (msg.type === "turn") {

      const div = document.createElement("div");

      div.className =
        "turn" + (msg.is_new ? " new-speaker" : "");

      div.style.borderLeftColor =
        colorFor(msg.speaker);

      const header = document.createElement("div");

      header.className = "turn-header";

      header.textContent =
        `Speaker ${msg.speaker + 1} (${msg.start}s - ${msg.end}s)`;

      div.appendChild(header);

      if (msg.text) {

        const textEl = document.createElement("div");

        textEl.className = "turn-text";

        textEl.textContent = msg.text;

        div.appendChild(textEl);

      }

      turnsEl.prepend(div);

    }

  };

};

startBtn.onclick = async () => {

  setStatus("Starting...");

  stream = await navigator.mediaDevices.getUserMedia({

    audio: {

      channelCount: 1,

      echoCancellation: false,

      noiseSuppression: false,

      autoGainControl: true,

      sampleRate: 16000,

    },

  });

  audioCtx = new AudioContext({ sampleRate: 16000 });

  if (audioCtx.sampleRate !== 16000) {

    console.warn(
      `AudioContext did not honor 16000Hz request (got ${audioCtx.sampleRate}Hz)`
    );

  }

  const source =
    audioCtx.createMediaStreamSource(stream);

  processorNode =
    audioCtx.createScriptProcessor(4096, 1, 1);

  processorNode.onaudioprocess = (evt) => {

    const input =
      evt.inputBuffer.getChannelData(0);

    const resampled =
      audioCtx.sampleRate === 16000
        ? Float32Array.from(input)
        : resampleTo16k(input, audioCtx.sampleRate, 16000);

    if (ws && ws.readyState === WebSocket.OPEN) {

      ws.send(resampled.buffer);

    }

  };

  source.connect(processorNode);

  processorNode.connect(audioCtx.destination);

  setStatus("Listening");

  startBtn.disabled = true;

  stopBtn.disabled = false;

  startTimer();

};

stopBtn.onclick = () => {

  if (processorNode) {

    processorNode.disconnect();

    processorNode = null;

  }

  if (audioCtx) {

    audioCtx.close();

    audioCtx = null;

  }

  if (stream) {

    stream.getTracks().forEach(track => track.stop());

    stream = null;

  }

  stopTimer();

  setStatus("Stopped Listening");

  startBtn.disabled = false;

  stopBtn.disabled = true;

};

disconnectBtn.onclick = () => {

  stopBtn.onclick();

  if (ws) {

    ws.close();

    ws = null;

  }

  resetTimer();
  setStatus("Disconnected");

};

function resampleTo16k(input, fromRate, toRate) {

  if (fromRate === toRate)
    return Float32Array.from(input);

  const ratio = fromRate / toRate;

  const outLength = Math.round(input.length / ratio);

  const out = new Float32Array(outLength);

  for (let i = 0; i < outLength; i++) {

    const srcPos = i * ratio;

    const i0 = Math.floor(srcPos);

    const i1 = Math.min(i0 + 1, input.length - 1);

    const frac = srcPos - i0;

    out[i] =
      input[i0] * (1 - frac) +
      input[i1] * frac;

  }

  return out;

}
