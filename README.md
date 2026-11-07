# GX9 Memo

GX9 Memo is a meeting-intelligence pipeline. It captures the audio of an online meeting, identifies the speakers, transcribes the speech, and uses a locally hosted large language model (LLM) to generate a structured meeting memo containing a summary, decisions, action items, commitments, risks and more.

The speech and language components (voice activity detection, speaker diarization, speech-to-text and the LLM) run locally on the project's own servers. The LLM is served by `llama.cpp` behind an OpenAI-compatible endpoint, so the model can be replaced without changing the rest of the pipeline.

The current automated entry point is **GX9 Memo V8** (`run_memo_v8.sh`).

> **Status:** Development and validation. The diarization, transcription and memo-generation components have been exercised individually and on recorded meetings. A complete live run of V8 on a new meeting is still pending. See section 10, Current Implementation Status.

## Contents

1. Project Overview
2. Key Features
3. System Architecture
4. Technology Stack
5. Folder Structure
6. Execution Workflow
7. Meeting Intelligence Output
8. Output Files and Storage
9. Performance Results
10. Current Implementation Status
11. Quick Start
12. Configuration
13. Remote Desktop Access
14. Audio Capture and Recorder Control
15. V6 and V8
16. Testing and Validation
17. Security and Privacy

---

## 1. Project Overview

Meeting notes are slow to write and easy to get wrong. GX9 Memo joins an online meeting through a browser bot, records what is said, labels each speaker, and produces a transcript and a structured JSON memo that can be reviewed afterwards.

Requirements that shaped the design:

- The LLM is self-hosted and quantized (Qwen3.5-4B, Q8_0), and sits behind an interface so it can be swapped.
- The diarization, transcription and memo-generation components are designed to operate independently of the meeting platform. Live audio capture has currently been demonstrated on one meeting platform.
- Diarization and transcription work on live audio (streaming pipeline) and on saved recordings (separate offline pipeline).

## 2. Key Features

- Meeting audio capture on a virtual desktop with PulseAudio.
- Browser-based access to the bot's desktop through noVNC.
- Voice activity detection (Silero VAD).
- Live speaker diarization using Silero VAD and WeSpeaker ECAPA-TDNN512 speaker embeddings.
- Speech-to-text with Whisper (faster-whisper, int8, CPU), one call per finished speaker turn.
- Speaker-attributed transcript.
- Local Qwen3.5-4B inference through `llama-server`.
- Structured memo with ten fields: summary, topics, decisions, action items, commitments, questions, follow-ups, risks, blockers and dependencies.
- The raw LLM response is kept next to the validated JSON for review.

## 3. System Architecture

```text
Online Meeting
     |
     v
Chrome Browser + PulseAudio (meet_sink)
     |
     v
Audio Capture (parec)
     |
     v
Audio Preprocessing (44.1 kHz stereo to 16 kHz mono)
     |
     v
Silero VAD
     |
     v
Speaker Diarization (ECAPA-TDNN512)
     |
     v
Speech-to-Text (faster-whisper, per speaker turn)
     |
     v
Speaker-attributed Transcript
     |
     v
Qwen3.5-4B (llama.cpp llama-server, 127.0.0.1:8090)
     |
     v
Meeting Intelligence JSON
     |
     v
Raw LLM Response (saved alongside)
```

Supporting services started by the recorder:

```text
Xvfb (:99) -> x11vnc (localhost:5900) -> websockify / noVNC (:6080) -> Chrome -> Online Meeting
```

## 4. Technology Stack

| Area | Components |
|---|---|
| Language | Python, Bash |
| Browser | Chrome / Chromium with a persistent profile |
| Virtual desktop | Xvfb, x11vnc, noVNC, websockify |
| Audio capture | PulseAudio, `parec`, FFmpeg |
| Voice activity detection | Silero VAD |
| Speaker embeddings | WeSpeaker ECAPA-TDNN512 (ONNX Runtime) |
| Speech recognition | faster-whisper (`base`, int8) |
| LLM | Qwen3.5-4B, GGUF Q8_0 |
| LLM serving | `llama.cpp` `llama-server` |
| Outputs | TXT, WAV, JSON |

Package versions and hardware requirements depend on the checked-out code, the installed model files and the server. Use the repository's own dependency files for exact versions.

## 5. Folder Structure

```text
gx9-memo-v3/
├── run_memo_v8.sh              # Main V8 launcher
├── run_memo_v7.sh              # V7 launcher
├── run_memo_v6.sh              # V6 launcher
├── run_memo_intelligence.sh    # Separate logged intelligence workflow
├── test_pipeline_offline.sh    # Offline pipeline test launcher
├── test_nemotron_on_gx9_meetings.py
├── integration/                # Live audio processing integration
├── diarization/
│   ├── asr/                    # ASR interface and Whisper backend
│   ├── benchmark/              # Offline and streaming evaluation
│   ├── diarization/            # Speaker assignment, memory and tracking
│   ├── embedding/              # Speaker embeddings and similarity
│   ├── frontend/               # Diarization frontend components
│   ├── models/                 # ASR and diarization model files
│   ├── offline/                # Offline audio pipeline
│   ├── preprocessing/          # Audio utilities, VAD, overlap detection
│   └── streaming/              # Streaming audio and diarization
├── llm/                        # Prompts and meeting_intelligence_runner.py
├── meeting_bot/
│   ├── scripts/                # memo_recorder.sh, memo_control.sh
│   └── audio_files/
│       ├── raw/                # Raw recordings
│       └── wav/                # WAV, transcripts, memo outputs
├── models/                     # Qwen GGUF model
├── llama.cpp/                  # llama.cpp source and build
├── logs/                       # Runtime and Qwen logs
├── output/                     # Pipeline and evaluation outputs
└── README.md
```

Runtime data such as the Chrome profile, recordings, model files and logs are created locally and should not be committed.

## 6. Execution Workflow

The following describes the implemented V8 execution flow. Complete end-to-end validation is pending.

1. `run_memo_v8.sh` accepts the meeting URL and checks that the required files, commands and Python imports are present.
2. It checks the Qwen health endpoint. If a healthy server is already running it is reused; otherwise `llama-server` is started and V8 waits until it is ready.
3. PulseAudio is checked and the recording environment is started (Xvfb, x11vnc, noVNC, Chrome, audio capture).
4. Chrome opens the meeting. A person uses noVNC to join and the host admits the bot. This step is manual.
5. Audio is captured from `meet_sink.monitor` and converted to 16 kHz mono.
6. The live pipeline runs Silero VAD, speaker diarization and Whisper, and writes the speaker-attributed transcript.
7. After the session ends, the memo step and shutdown described below run (`llm/meeting_intelligence_runner.py` compacts the transcript, sends it to Qwen, validates the answer and writes the memo files).

### Shutdown on Ctrl+C

After recording has started, pressing Ctrl+C triggers the V8 shutdown workflow:

1. Stops the live transcription pipeline.
2. Stops the audio recorder through the recorder control script.
3. Waits for the recorder and the RAW-to-WAV conversion to finish, then pauses briefly (2 seconds) for the transcript files to settle.
4. Checks for the current session transcript.
5. Runs the meeting intelligence generator if a valid, non-empty transcript is available.
6. Stops the Qwen server only if it was started by V8, unless `KEEP_QWEN=1` is set.

This workflow applies once the recorder has started and passed its startup check. Before that point, Ctrl+C simply exits the launcher (exit code 130) and stops Qwen if V8 started it; no memo is generated. If the recorder exits during startup, V8 reports an error and exits.

### Transcript selection

A marker file is created just before recording starts, so transcripts from earlier sessions are excluded. After the recording session ends, V8 identifies the newest transcript file created or modified after that marker. It checks whether the selected transcript is non-empty before passing it to the meeting intelligence runner. If the selected transcript is missing or empty, V8 reports an error and memo generation is skipped. V8 also checks that the Qwen server is healthy before sending the transcript; if it is not, the transcript is kept and no memo is generated.

### Transcript compaction

Before the LLM call the runner removes the `[MM:SS - MM:SS]` timestamps and merges consecutive turns by the same speaker. The transcript file on disk is not changed. On one 33-minute meeting this reduced the prompt from 13,415 to 4,982 tokens.

### Replacing the LLM

The meeting intelligence runner communicates through an OpenAI-compatible `/v1/chat/completions` endpoint. The current V8 launcher is configured specifically for Qwen3.5-4B at `http://127.0.0.1:8090`.

To use another model or server, update the V8 launcher configuration and the runner's API endpoint and model identifier consistently. Changing `QWEN_BASE_URL` in the runner alone does not change the launcher's health check or model startup configuration.

Thinking mode is disabled for Qwen3.5 through `chat_template_kwargs`.

## 7. Meeting Intelligence Output

The memo contains exactly these ten top-level fields:

| Field | Description |
|---|---|
| `summary` | Meeting overview |
| `topics` | Topics discussed |
| `decisions` | Decisions made |
| `action_items` | Tasks, each with `task`, `owner` and `deadline` |
| `commitments` | Promises made |
| `questions` | Questions with `question`, `asked_by`, `answered_by` and `answer` |
| `follow_ups` | Items requiring further discussion |
| `risks` | Identified risks |
| `blockers` | Current obstacles |
| `dependencies` | Dependencies between tasks |

Speakers appear as in the transcript ("Speaker 1"). A real name is used only when the transcript states it.

### JSON validation

The meeting intelligence runner validates the LLM response before saving it:

- Checks that the response contains valid JSON.
- Confirms that the root value is a JSON object.
- Checks for all 10 required top-level fields.
- Rejects missing or unexpected top-level fields.
- Confirms that exactly 10 top-level fields are present.

The validator exits with code 2 when JSON parsing or top-level schema validation fails. Nested field structures and data types are not yet fully validated.

The validated JSON output and raw LLM response are saved separately for review and debugging.

Runner settings: temperature 0.1, maximum output 1,800 tokens, request timeout 2,400 seconds, default endpoint `http://127.0.0.1:8090`.

## 8. Output Files and Storage

Files are written under `meeting_bot/audio_files/`, named by the session start time.

| Artifact | Location and example name |
|---|---|
| Raw recording | `raw/meeting_<YYYYMMDD_HHMMSS>.raw` |
| WAV recording | `wav/meeting_<YYYYMMDD_HHMMSS>.wav` |
| Transcript | `wav/meeting_<YYYYMMDD_HHMMSS>_transcript.txt` |
| Memo JSON | `wav/meeting_<YYYYMMDD_HHMMSS>_llm_output.json` |
| Raw LLM response | `wav/meeting_<YYYYMMDD_HHMMSS>_llm_raw.txt` |
| Qwen log | `logs/qwen_v8.log` |
| Evaluation outputs | `output/` |

Transcript format:

```text
[00:12 - 00:19] Speaker 1
Text spoken in this turn.
```

## 9. Performance Results

Observed on one real meeting: 33 minutes, four speakers, CPU only (8 vCPU, no GPU). These results represent one observed meeting run and should not be treated as guaranteed performance benchmarks.

| Measure | Observed |
|---|---|
| Transcript size | 30,467 characters (20,137 after compaction) |
| Prompt size | 13,415 tokens before compaction, 4,982 after |
| Output size | 929 tokens |
| Prompt processing speed | about 18 to 22 tokens per second |
| Generation speed | about 4.2 to 4.7 tokens per second |
| Total memo generation time | about 490 seconds |

Memo time grows with the length of the meeting.

## 10. Current Implementation Status

| Component | Status |
|---|---|
| Meeting audio capture | Implemented |
| Voice activity detection and speaker diarization | Tested on available recordings (see below) |
| Whisper transcription | Implemented |
| Qwen memo generation | Tested independently on a recorded 33-minute meeting |
| V8 automated Qwen startup, reuse and shutdown | Implemented |
| Complete V8 live workflow | End-to-end validation pending |
| Offline test with a 17-speaker recording | Pending |
| Validation of fields inside each memo key | Pending |
| Splitting of very long transcripts | Pending |
| Evaluation of a faster model or GPU for shorter processing time | Pending |

Test evidence behind the "tested" entries:

- Diarization benchmark: correct speaker-count detection across 7 ground-truth recordings containing 1 to 6 speakers. This result does not establish perfect speaker attribution.
- Unit tests: 20 pytest tests collected in the diarization project; 11 passed and 9 skipped (see section 16).
- Memo generation: valid ten-field JSON for the 33-minute meeting in section 9.

These results do not by themselves show that the complete live V8 workflow has passed an end-to-end test.

---

## 11. Quick Start

1. Open a tunnel to the server from your local computer and keep it open (see section 13, Remote Desktop Access).
2. Start V8 from the project folder:

   ```bash
   cd ~/gx9-memo-v3
   ./run_memo_v8.sh "<MEETING_URL>"
   ```

3. Open `http://localhost:6080/vnc.html` in your local browser, join the meeting in the bot's Chrome, and have the host admit the bot. Joining is manual.
4. When the meeting ends, press **Ctrl+C once** in the V8 terminal. V8 initiates recorder and pipeline shutdown and attempts to generate the meeting memo from the session transcript. It stops Qwen only if it started it.
5. Find the results in `meeting_bot/audio_files/wav/` (see section 8, Output Files and Storage).

## 12. Configuration

Defaults used by V8:

| Setting | Default |
|---|---|
| Qwen model | `models/Qwen3.5-4B-Q8_0.gguf` |
| `llama-server` binary | `llama.cpp/build/bin/llama-server` |
| Qwen host and port | `127.0.0.1:8090` |
| Qwen context | `20480` |
| Qwen threads | `8` |
| Qwen startup wait | `180` seconds |
| Qwen log | `logs/qwen_v8.log` |
| noVNC port | `6080` |
| VNC port | `5900` (localhost only) |
| Virtual display | `:99` |

Environment variables read by V8:

| Variable | Default | Description |
|---|---|---|
| `QWEN_THREADS` | `8` | CPU threads for `llama-server` |
| `QWEN_CTX` | `20480` | Context size in tokens |
| `QWEN_WAIT` | `180` | Seconds to wait for Qwen to become ready |
| `KEEP_QWEN` | `0` | `1` leaves a Qwen server started by V8 running after cleanup |

The meeting intelligence runner reads `QWEN_BASE_URL`, which defaults to `http://127.0.0.1:8090`. This endpoint must match the endpoint configured in the V8 launcher.

```bash
QWEN_THREADS=8 QWEN_CTX=20480 ./run_memo_v8.sh "<MEETING_URL>"
```

If `QWEN_CTX` is changed while a Qwen server is already running, the new value has no effect, because V8 reuses the running server. Stop that server first so V8 starts a new one.

Prerequisite check, from the project root:

```bash
for cmd in python3 curl ss ffmpeg Xvfb x11vnc pactl parec websockify; do
    printf "%-12s : " "$cmd"
    command -v "$cmd" || echo "MISSING"
done
```

## 13. Remote Desktop Access

The bot's Chrome runs on a virtual display. It is viewed and controlled from a browser through noVNC, reached over a tunnel to port 6080 on the server:

```bash
ssh -i /path/to/your-key.pem -L 6080:localhost:6080 <USER>@<SERVER_HOST>
```

Where SSH key access is not available, an equivalent port-forwarding method to the same remote port is used instead. With the tunnel open, open `http://localhost:6080/vnc.html` in your local browser.

The bot uses a persistent Chrome profile signed in to a dedicated bot account. Without that sign-in, the meeting service refuses the join. The sign-in is done once through noVNC and reused by later runs.

The VNC port and the Qwen endpoint are not exposed to the public internet.

## 14. Audio Capture and Recorder Control

The recorder is `meeting_bot/scripts/memo_recorder.sh`. Chrome plays the meeting into a PulseAudio null sink named `meet_sink`, and `parec` records its monitor (`meet_sink.monitor`) as 44.1 kHz, stereo, 16-bit PCM. The live pipeline converts this to 16 kHz mono, collecting about one second of audio before each resampling step because resampling very short pieces separately degrades the audio. Raw audio is written to `raw/` and converted to WAV with FFmpeg under `wav/`.

The controller `meeting_bot/scripts/memo_control.sh` (`status`, `pause`, `resume`, `stop`) manages the `parec` recording process only; it does not manage Chrome or the meeting session. During a V8 run the launcher coordinates shutdown, so the controller is not needed.

### Speaker diarization and transcription

Diarization is an in-house implementation: Silero VAD finds speech, a WeSpeaker ECAPA-TDNN512 model produces a 192-dimensional embedding per segment, and custom clustering (speaker manager and speaker memory, with hysteresis and a candidate stage before a new speaker is created) assigns speaker labels. Thresholds are in `diarization/config.py`.

Transcription uses faster-whisper `base` (int8, CPU) behind an `ASRBackend` interface, one call per finished speaker turn. An earlier Sherpa-ONNX streaming recognizer is kept in the code as an alternative backend.

## 15. V6 and V8

V8 reuses the V6 diarization and transcription integration (`integration/meeting_bot_diarization_integration_v3.py`) and adds the Qwen handling and cleanup.

| Area | V6 | V8 |
|---|---|---|
| Entry point | `run_memo_v6.sh` | `run_memo_v8.sh` |
| Integration pipeline | `integration/meeting_bot_diarization_integration_v3.py` | Same |
| Qwen | Started separately by hand | Health check, start or reuse, and stop handled by the launcher |
| Qwen port | 8080 in older notes | 8090 |
| Memo generation | Run separately | Run by the launcher's cleanup when a session transcript is found |

Shared files are used by several launchers, so a change to the ASR or integration code affects V6 as well as V8.

## 16. Testing and Validation

| Test | Purpose |
|---|---|
| `diarization/benchmark/offline/benchmark_accuracy.py` | Speaker-count accuracy on 7 recordings with known speaker counts (1 to 6 speakers) |
| `pytest tests/` in `diarization/` | Unit tests for the embedding, similarity, VAD and pipeline components (20 collected: 11 passed, 9 skipped) |
| `integration/test_v2_pipeline_offline.py` | Diagnostic test that feeds a known-good 16 kHz WAV through the V2 `StreamingPipeline.feed_chunk()` path in 100 ms chunks to help isolate pipeline and VAD issues from live audio capture and resampling issues. |
| `test_pipeline_offline.sh` | Offline run of the pipeline on a saved recording (check the input paths in the script first) |
| `test_nemotron_on_gx9_meetings.py` | Nemotron diarization evaluation on GX9 meetings (needs its own model files) |
| `python3 llm/meeting_intelligence_runner.py <transcript>` | Memo step alone on an existing transcript |

**Note:** This diagnostic script uses a hardcoded input recording (`meeting_bot/audio_files/wav/meeting_20260817_131708_16k.wav`) set in the `AUDIO_PATH` variable. That recording is not currently present on the server, so `AUDIO_PATH` must be changed to point at an available 16 kHz mono WAV before the test can run. If the file is missing, the script prints an error and exits.

Run it from the `integration/` folder:

```bash
cd ~/gx9-memo-v3/integration
python3 test_v2_pipeline_offline.py
```

### Offline diarization accuracy benchmark

The benchmark checks whether the offline diarization pipeline predicts the correct number of speakers on recordings whose speaker count is known.

Run from the `diarization/` folder:

```bash
cd ~/gx9-memo-v3/diarization
python3 benchmark/offline/benchmark_accuracy.py
```

The script reads the recordings from `diarization/audio/offline/` (not committed to the repository) and skips any file it cannot find.

Results from the latest run:

| Audio file | Ground-truth speakers | Predicted speakers | Segments | Result |
|---|---|---|---|---|
| `single_speaker.wav` | 1 | 1 | 7 | Correct |
| `conversation.wav` | 2 | 2 | 4 | Correct |
| `conv3.wav` | 3 | 3 | 5 | Correct |
| `ahnss.wav` | 4 | 4 | 36 | Correct |
| `afjiv.wav` | 5 | 5 | 9 | Correct |
| `edixl.wav` | 6 | 6 | 14 | Correct |
| `shortturns.wav` | 1 | 1 | 2 | Correct |

Overall: 7 of 7 recordings have the correct speaker count (100%).

Reports are written to `diarization/benchmark/offline/accuracy/` as `accuracy.csv`, `accuracy_report.txt` and `summary.txt`. A copy of an earlier run is kept in `accuracy_previous_20261104_114912/`.

This benchmark measures speaker-count accuracy only. It is not a frame-level Diarization Error Rate (DER) evaluation and does not show that every individual segment was assigned to the correct speaker. No DER evaluation has been done, because frame-level annotated ground truth is not available for these recordings.

### Unit tests

Run from the `diarization/` folder:

```bash
cd ~/gx9-memo-v3/diarization
python3 -m pytest tests/ -v
```

Latest result: 20 tests collected, 11 passed, 9 skipped, in about one second.

| Test file | Result |
|---|---|
| `test_embedding.py` | 3 passed (model loads, too-short input returns nothing, output is unit norm) |
| `test_similarity.py` | 5 passed (normalization and cosine similarity) |
| `test_vad.py` | 3 passed, 1 skipped (the skipped test needs a real speech recording) |
| `test_pipeline.py` | 8 skipped (known-file speaker counts and short-turn handling need the test recordings) |

The skipped tests depend on audio recordings that the tests did not find, so they were not run. The speaker-count checks they cover were run separately by the benchmark above.

### What each evaluation measures

| Evaluation | What it measures |
|---|---|
| Speaker-count accuracy | Whether the predicted number of speakers matches the known number |
| DER (not yet evaluated) | Diarization errors over time: missed speech, false alarms and speaker confusion |
| Unit tests | Whether individual components behave as expected |

### Test environment

| Item | Value |
|---|---|
| Python | 3.14.6 (pytest 9.0.3) |
| Hardware | CPU only, 8 vCPU, no GPU |
| VAD model | `diarization/models/silero_vad.onnx` |
| Speaker embedding model | `diarization/models/ecapa_tdnn512.onnx` |
| Speech recognition | faster-whisper `base`, int8 |
| Audio format | 16 kHz mono |

Areas that should be reviewed on every new meeting: valid recording, speaker count and transitions against what actually happened, readable transcript, valid ten-field JSON, clean shutdown, and no reuse of an earlier session's files.

## 17. Security and Privacy

- Do not commit SSH keys, passwords, tokens, cookies or credentials.
- Do not commit the Chrome profile or other browser session data.
- Do not commit meeting audio, transcripts or generated memos without authorization.
- Keep Qwen bound to `127.0.0.1` and VNC bound to localhost; reach them through a tunnel.
- Review `.gitignore` so runtime data, model files, logs and secrets are excluded.
- Obtain the required participant and organizational approval before recording or transcribing a meeting.
- Restrict access to meeting artifacts and define retention and deletion rules.
- Treat the generated memo as a machine-generated draft that needs human review.
