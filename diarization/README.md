# Speaker Diarization using ECAPA-TDNN, Silero VAD and Sherpa-ONNX ASR

Real-time and offline speaker diarization system with live speech transcription using **Silero Voice Activity Detection (VAD)**, **WeSpeaker ECAPA-TDNN512 speaker embeddings**, **online speaker clustering**, and **Sherpa-ONNX streaming Automatic Speech Recognition (ASR)**.

The system performs speaker segmentation, speaker identification, speaker tracking, and speech transcription for both offline audio files and real-time streaming audio. It also provides a browser-based frontend for live speaker diarization and transcription.

---

# Overview

This project implements a complete end-to-end speaker diarization pipeline capable of identifying multiple speakers from a conversation and assigning each speech segment to the correct speaker.

The pipeline consists of:

- Voice Activity Detection (Silero VAD)
- Speaker Embedding Extraction (ECAPA-TDNN512 ONNX)
- Online Speaker Clustering
- Speaker Memory Management
- Speaker Attribution
- Sherpa-ONNX Streaming ASR
- Browser-based Live Streaming Frontend
- Offline Batch Processing
- Accuracy and Latency Benchmarking

The project supports both offline audio processing and real-time streaming while maintaining consistent speaker identities throughout a conversation.

---

# Features

## Speaker Diarization

- Offline speaker diarization
- Streaming speaker diarization
- Online speaker clustering
- Dynamic speaker enrollment
- Speaker memory management
- Speaker centroid updates
- Speaker similarity matching
- Automatic speaker assignment
- Configurable maximum speaker count

---

## Voice Activity Detection

- Silero VAD ONNX model
- Speech/non-speech detection
- Endpoint detection
- Silence removal
- Speech segment generation

---

## Speaker Embedding

- WeSpeaker ECAPA-TDNN512
- ONNX Runtime inference
- 192-dimensional speaker embeddings
- Cosine similarity matching
- L2 normalization

---

## Automatic Speech Recognition

- Sherpa-ONNX Streaming ASR
- Live transcription
- Offline transcription
- Speaker-attributed transcripts

---

## Browser Frontend

- Live microphone streaming
- WebSocket communication
- Real-time transcription
- Real-time speaker labels
- Live speaker updates

---

## Outputs

The pipeline automatically generates:

- JSON transcript
- RTTM diarization file
- Speaker-wise audio clips
- Benchmark reports
- Accuracy reports
- Latency reports

---

# Architecture

```
                  Audio Input
         (Offline File / Live Microphone)
                       │
                       ▼
               Audio Preprocessing
                       │
                       ▼
                Silero VAD (ONNX)
                       │
                       ▼
               Speech Segmentation
                       │
                       ▼
        ECAPA-TDNN512 Speaker Embeddings
                       │
                       ▼
          Online Speaker Clustering
                       │
                       ▼
          Speaker Memory Management
                       │
          Speaker Attribution
                       │
                       ▼
          Sherpa-ONNX Streaming ASR
                       │
                       ▼
     JSON • RTTM • Speaker Audio • Browser UI
```

---

# Tested Environment

The project has been tested on the following environment.

| Component | Version |
|-----------|---------|
| Ubuntu | 24.04 LTS |
| Python | 3.13 |
| ONNX Runtime | CPU |
| Silero VAD | ONNX |
| WeSpeaker ECAPA-TDNN512 | ONNX |
| Sherpa-ONNX | Latest Stable |
| Pytest | 8.x |

---

# Technologies Used

- Python
- ONNX Runtime
- NumPy
- SciPy
- Silero VAD
- WeSpeaker ECAPA-TDNN512
- Sherpa-ONNX
- FastAPI
- WebSockets
- Pytest

---

# Project Highlights

During development the following capabilities were implemented and validated.

- Offline speaker diarization
- Streaming speaker diarization
- Browser-based live speaker diarization
- Speaker memory management
- Online clustering
- Speaker similarity scoring
- Threshold tuning
- Speaker ID assignment improvements
- JSON transcript generation
- RTTM generation
- Per-speaker audio generation
- Offline benchmarking
- Streaming benchmarking
- Accuracy benchmarking
- Latency benchmarking
- Synthetic data generation for testing
- Ground-truth based validation
- Automated regression testing using Pytest

---
# Project Structure

```
diarization_ecapa/
│
├── asr/                            # Sherpa-ONNX ASR
├── audio/
│   ├── offline/                    # Offline test audio files
│   ├── streaming/                  # Streaming test audio
│   └── temp/
│
├── benchmark/
│   ├── offline/
│   │   ├── accuracy/
│   │   └── latency/
│   │
│   └── streaming/
│       ├── accuracy/
│       └── latency/
│
├── diarization/
│
├── docs/
│
├── embedding/
│
├── frontend/
│
├── models/
│   ├── asr/
│   ├── ecapa_tdnn512.onnx
│   └── silero_vad.onnx
│
├── offline/
│
├── output/
│   ├── diarization_logs/
│   ├── json/
│   └── speaker_audio/
│
├── preprocessing/
│
├── streaming/
│
├── tests/
│
├── config.py
├── inspect_model.py
├── onnx_session.py
├── build_synthetic_test.py
├── requirements.txt
└── README.md
```

---

# System Requirements

The project has been tested on:

- Ubuntu 24.04 LTS
- Python 3.13
- CPU-only inference
- ONNX Runtime
- Git

Recommended hardware:

- Intel/AMD CPU
- Minimum 8 GB RAM
- 15 GB free disk space

GPU is **not required**.

---

# Clone the Repository

```bash
git clone https://github.com/<your-username>/<repository-name>.git

cd <repository-name>
```

---

# Create Python Environment

Although optional, using a virtual environment is recommended.

```bash
python3 -m venv venv
```

Activate it

```bash
source venv/bin/activate
```

---

# Install Python Dependencies

Install all required Python packages.

```bash
pip install -r requirements.txt
```

If using Ubuntu system Python:

```bash
pip install -r requirements.txt --break-system-packages
```

---

# Ubuntu Dependencies

Install the required system packages.

```bash
sudo apt update

sudo apt install \
python3 \
python3-pip \
python3-venv \
ffmpeg \
git \
wget \
build-essential \
libsndfile1
```
[O
---

# Python Requirements

The project uses the following major Python libraries.

- numpy
- scipy
- soundfile
- librosa
- onnxruntime
- sherpa-onnx
- fastapi
- uvicorn
- websockets
- pytest

Install everything using

```bash
pip install -r requirements.txt
```

---

# Download Required Models

The project requires three models.

## 1. Silero VAD

Place the model here

```
models/
    silero_vad.onnx
```

---

## 2. ECAPA Speaker Embedding Model

Download the official WeSpeaker ECAPA-TDNN512 ONNX model.

```bash
cd models

wget https://huggingface.co/Wespeaker/wespeaker-ecapa-tdnn512-LM/resolve/main/voxceleb_ECAPA512_LM.onnx \
-O ecapa_tdnn512.onnx

cd ..
```

The final directory should be

```
models/

├── ecapa_tdnn512.onnx
├── silero_vad.onnx
└── asr/
```

---

## 3. Sherpa-ONNX ASR Model

Download the Sherpa-ONNX streaming ASR model and place it inside

```
models/asr/
```

Example

```
models/

└── asr/

    ├── encoder.onnx
    ├── decoder.onnx
    ├── joiner.onnx
    ├── tokens.txt
    └── ...
```

---

# Verify the ECAPA Model

Before running the diarization pipeline, verify that the speaker embedding model loads correctly.

Run

```bash
python3 inspect_model.py
```

Expected output

```
Loaded OK

Embedding dimension = 192

Smoke test OK
```

A successful inspection confirms:

- ONNX model loads correctly
- ONNX Runtime is working
- Embedding dimension is correct
- Audio preprocessing is functioning
- Speaker embedding extraction is successful

---

# Verify Project Installation

Run the complete test suite.

```bash
pytest tests/ -v
```

Expected output

```
20 passed
```

This verifies

- ECAPA model
- VAD
- Embedding extraction
- Cosine similarity
- Offline pipeline
- Streaming components
- Regression tests

---

# Configuration

Most project parameters can be modified from

```
config.py
```

Configuration includes

- Audio settings
- VAD configuration
- Threshold configuration
- Speaker memory
- Embedding model
- ASR settings
- Browser frontend configuration

Avoid changing threshold values without rerunning the benchmark scripts, as speaker assignment accuracy depends on the interaction between multiple thresholds.

---

# Running the Speaker Diarization Pipeline

The project supports three execution modes:

1. Offline diarization
2. Streaming diarization
3. Browser-based live diarization

---

# Offline Speaker Diarization

Offline mode processes an entire WAV file and generates diarization results after the audio has finished processing.

Run:

```bash
python3 offline/process_audio.py audio/offline/<audio_file>.wav
```

Example:

```bash
python3 offline/process_audio.py audio/offline/conversation.wav
```

Another example:

```bash
python3 offline/process_audio.py audio/offline/conv3.wav
```

For the additional evaluation files:

```bash
python3 offline/process_audio.py audio/offline/ahnss.wav
```

```bash
python3 offline/process_audio.py audio/offline/afjiv.wav
```

```bash
python3 offline/process_audio.py audio/offline/edixl.wav
```

---

# Offline Output

Running the offline pipeline automatically generates

```
output/

├── json/
│   ├── conversation.json
│   ├── conv3.json
│   ├── afjiv.json
│   └── ...
│
├── diarization_logs/
│   ├── conversation.rttm
│   ├── conv3.rttm
│   ├── afjiv.rttm
│   └── ...
│
└── speaker_audio/
    ├── speaker_1.wav
    ├── speaker_2.wav
    └── ...
```

---

# JSON Output

Each processed file produces a JSON transcript containing

- Speaker labels
- Start time
- End time
- Transcribed text
- Metadata

Example

```json
{
    "speaker":1,
    "start":15.62,
    "end":18.41,
    "text":"Hello everyone."
}
```

---

# RTTM Output

The project also generates RTTM files compatible with standard diarization evaluation tools.

Example

```
SPEAKER conversation 1 12.50 2.34 <NA> <NA> speaker1 <NA> <NA>
```

---

# Speaker Audio Output

Every detected speaker segment is also exported as an individual WAV file for manual verification.

Example

```
speaker_1.wav

speaker_2.wav

speaker_3.wav
```

---

# Streaming Speaker Diarization

Streaming mode processes incoming audio chunk-by-chunk while maintaining speaker identities throughout the conversation.

Example usage:

```python
from config import PipelineConfig

from streaming.streaming_pipeline import StreamingPipeline

from streaming.microphone import MicrophoneSource

def on_turn(result):
    print(
        f"Speaker {result.speaker} "
        f"{result.start:.2f}-{result.end:.2f}"
    )

pipeline = StreamingPipeline(
    PipelineConfig(),
    on_turn=on_turn
)

pipeline.run(
    MicrophoneSource(
        device=None,
        samplerate=16000
    )
)
```

Streaming performs

- Voice Activity Detection
- Speaker Embedding Extraction
- Online Speaker Clustering
- Speaker Assignment
- Live ASR

in real time.

---

# Browser Frontend

The project includes a browser frontend for live speaker diarization.

Start the server

```bash
python3 frontend/server.py --host 0.0.0.0 --port 8000
```

Open

```
http://localhost:8000
```

If running on a remote Ubuntu server

```bash
ssh -L 8000:localhost:8000 ubuntu@<server-ip>
```

Then open

```
http://localhost:8000
```

---

# Browser Features

The browser frontend supports

- Live microphone capture
- Live speaker diarization
- Live transcription
- Real-time speaker updates
- Automatic WebSocket communication

Every detected speech segment is displayed with

- Speaker ID
- Start time
- End time
- Transcript

---

# Browser Speaker IDs

The browser displays speakers as

```
Speaker 1

Speaker 2

Speaker 3

...
```

instead of zero-based numbering.

---

# Limiting Maximum Speakers

For conversations with a known number of speakers, the maximum speaker count can be restricted.

Example

```bash
MAX_SPEAKERS=2 python3 frontend/server.py
```

This prevents unnecessary enrollment of additional speakers.

---

# Supported Audio Format

Recommended audio format

- WAV
- Mono
- 16 kHz
- PCM

Example

```
conversation.wav
```

---

# Sample Test Files

The project includes multiple bundled test recordings.

```
audio/offline/

single_speaker.wav

conversation.wav

conv3.wav

shortturns.wav

ahnss.wav

afjiv.wav

edixl.wav
```

These recordings cover

- Single speaker
- Two speakers
- Three speakers
- Four speakers
- Five speakers
- Six speakers

and are used for functional testing and benchmark evaluation.

---

# Typical Console Output

```
Speakers: 6

Merged Segments

Speaker 1

Speaker 2

Speaker 3

...

Wrote:

output/json/edixl.json

output/diarization_logs/edixl.rttm
```

Successful execution confirms that

- Speaker diarization completed
- Speaker clustering completed
- Transcription completed
- JSON output generated
- RTTM output generated
- Speaker audio exported

---
# Testing

The project includes an extensive test suite to verify every major component of the speaker diarization pipeline.

Testing covers

- ECAPA embedding extraction
- Voice Activity Detection (VAD)
- Speaker similarity computation
- Offline speaker diarization
- Streaming speaker diarization
- Speaker clustering
- Regression testing
- Ground-truth validation

---

# Running the Complete Test Suite

Execute all tests using Pytest.

```bash
pytest tests/ -v
```

Example output

```
=========================
20 passed
=========================
```

The test suite validates

- ECAPA model loading
- Embedding generation
- Embedding normalization
- Cosine similarity
- VAD
- Offline pipeline
- Speaker counting
- Short speech segment handling
- Streaming components

---

# Pipeline Regression Tests

Run only the offline pipeline tests.

```bash
pytest tests/test_pipeline.py -v
```

Example

```
test_known_file_speaker_count[conv3.wav-3]

PASSED

test_known_file_speaker_count[conversation.wav-2]

PASSED
```

These tests ensure that the pipeline continues to produce the expected speaker count after any code modification.

---

# Ground Truth Validation

The benchmark uses known speaker counts for each bundled audio file.

| Audio File | Expected Speakers |
|------------|------------------|
| single_speaker.wav | 1 |
| shortturns.wav | 1 |
| conversation.wav | 2 |
| conv3.wav | 3 |
| ahnss.wav | 4 |
| afjiv.wav | 5 |
| edixl.wav | 6 |

These recordings were used as reference files for validating the offline and streaming pipelines.

---

# Offline Accuracy Benchmark

Run

```bash
python3 -m benchmark.offline.benchmark_accuracy
```

Generated files

```
benchmark/

offline/

accuracy/

├── accuracy.csv

├── accuracy_report.txt

└── summary.txt
```

Example summary

```
Files tested : 7

Speaker-count correct : 7/7

Accuracy : 100%
```

The benchmark compares

- Ground-truth speaker count
- Predicted speaker count
- Correct / Incorrect prediction
- Number of detected speech segments

---

# Offline Latency Benchmark

Run

```bash
python3 -m benchmark.offline.benchmark_latency --repeats 10
```

Generated output

```
benchmark/

offline/

latency/

├── latency.csv

├── latency_report.txt

└── summary.txt
```

Latency metrics include

- Average runtime
- Median runtime
- P50
- P90
- P95
- P99
- Real-Time Factor (RTF)

These metrics help evaluate the computational performance of the offline pipeline.

---

# Streaming Accuracy Benchmark

Run

```bash
python3 -m benchmark.streaming.benchmark_accuracy
```

Generated files

```
benchmark/

streaming/

accuracy/

├── accuracy.csv

├── accuracy_report.txt

└── summary.txt
```

The streaming benchmark uses the same set of ground-truth recordings through the simulated microphone pipeline.

Example result

```
Files tested : 7

Speaker-count correct : 7/7

Accuracy : 100%
```

---

# Streaming Latency Benchmark

Run

```bash
python3 -m benchmark.streaming.benchmark_streaming --repeats 3
```

Generated output

```
benchmark/

streaming/

latency/

├── latency.csv

├── latency_report.txt

└── summary.txt
```

The benchmark measures

- Chunk processing latency
- Streaming throughput
- Real-Time Factor
- End-to-end processing time

---

# Testing Additional Speaker Recordings

The project was extended to support additional recordings with higher speaker counts.

New evaluation files

```
audio/offline/

ahnss.wav

afjiv.wav

edixl.wav
```

represent

- 4 speakers
- 5 speakers
- 6 speakers

respectively.

The benchmark ground truth was updated accordingly.

---

# Running Individual Offline Tests

Examples

```bash
python3 offline/process_audio.py audio/offline/single_speaker.wav
```

```bash
python3 offline/process_audio.py audio/offline/conversation.wav
```

```bash
python3 offline/process_audio.py audio/offline/conv3.wav
```

```bash
python3 offline/process_audio.py audio/offline/ahnss.wav
```

```bash
python3 offline/process_audio.py audio/offline/afjiv.wav
```

```bash
python3 offline/process_audio.py audio/offline/edixl.wav
```

Each execution generates

- JSON transcript
- RTTM file
- Speaker audio clips

---

# Model Verification

Before running benchmarks, verify that the embedding model loads correctly.

```bash
python3 inspect_model.py
```

Expected output

```
Loaded OK

Embedding dimension = 192

Smoke test OK
```

---

# Verified Results

The final implementation was validated using both automated tests and benchmark evaluations.

✔ ECAPA-TDNN512 model successfully loaded

✔ Speaker embedding extraction verified

✔ Voice Activity Detection verified

✔ Offline pipeline validated

✔ Streaming pipeline validated

✔ Browser frontend tested

✔ Offline accuracy benchmark completed

✔ Streaming accuracy benchmark completed

✔ Latency benchmarks completed

✔ JSON generation verified

✔ RTTM generation verified

✔ Speaker audio generation verified

✔ Pytest regression tests passed

---

# Final Evaluation Summary

| Test | Result |
|-------|--------|
| ECAPA Model Inspection | Passed |
| Pytest Test Suite | 20 / 20 Passed |
| Offline Accuracy | 7 / 7 (100%) |
| Streaming Accuracy | 7 / 7 (100%) |
| Offline Pipeline | Passed |
| Streaming Pipeline | Passed |
| Browser Frontend | Verified |
| JSON Output | Verified |
| RTTM Output | Verified |
| Speaker Audio Export | Verified |

---

# Notes

The current benchmark evaluates **speaker-count accuracy** using known ground truth.

This is different from **Diarization Error Rate (DER)**, which requires frame-level speaker annotations.

The bundled benchmark provides a reliable regression test for validating speaker identification performance after code changes or threshold tuning.

---

# 10. Testing

The project was validated using both automated unit tests and end-to-end benchmarking.

---

## Model Verification

Before running the pipeline, verify that the ECAPA embedding model loads correctly.

```bash
python3 inspect_model.py
```

Expected output:

- Model loads successfully
- Input shape: `[B, T, 80]`
- Output shape: `[B, 192]`
- Embedding dimension: **192**
- Smoke test passes

Example:

```
Loaded OK.
Embedding dim = 192
Smoke test OK
```

---

## Complete Test Suite

Run all tests.

```bash
pytest tests/ -v
```

Tests include:

- Embedding extraction
- Speaker similarity
- VAD
- Offline pipeline
- Short-turn regression
- Multi-speaker validation

Final Result:

```
20 passed
```

---

## 10.3 Offline Accuracy Benchmark

Run

```bash
python3 -m benchmark.offline.benchmark_accuracy
```

Output files

```
benchmark/offline/accuracy/

accuracy.csv
accuracy_report.txt
summary.txt
```

Ground truth tested

| Audio | Expected Speakers |
|--------|-------------------|
| single_speaker.wav | 1 |
| shortturns.wav | 1 |
| conversation.wav | 2 |
| conv3.wav | 3 |
| ahnss.wav | 4 |
| afjiv.wav | 5 |
| edixl.wav | 6 |

Result

```
Files Tested : 7

Speaker Count Accuracy : 7 / 7

Accuracy : 100%
```

---

## Offline Latency Benchmark

Run

```bash
python3 -m benchmark.offline.benchmark_latency --repeats 10
```

This measures

- Processing time
- Real Time Factor (RTF)
- Average latency
- P50
- P90
- P95
- P99

Output

```
benchmark/offline/latency/
```

---

## Streaming Accuracy Benchmark

Run

```bash
python3 -m benchmark.streaming.benchmark_accuracy
```

Streaming pipeline is executed through the simulated microphone rather than the offline pipeline.

Ground truth

- 1 speaker
- 2 speakers
- 3 speakers
- 4 speakers
- 5 speakers
- 6 speakers
- Short turns

Result

```
Files Tested : 7

Speaker Count Accuracy : 7 / 7

Accuracy : 100%
```

Outputs

```
benchmark/streaming/accuracy/

accuracy.csv
accuracy_report.txt
summary.txt
```

---

## 10.6 Streaming Latency Benchmark

Run

```bash
python3 -m benchmark.streaming.benchmark_streaming --repeats 3
```

Measures

- Streaming latency
- Chunk processing delay
- Average processing time
- Real Time Factor

Results are written to

```
benchmark/streaming/latency/
```

---

## Manual Offline Testing

Run

```bash
python3 offline/process_audio.py audio/offline/conversation.wav
```

or

```bash
python3 offline/process_audio.py audio/offline/edixl.wav
```

Outputs

```
output/json/

output/diarization_logs/

output/speaker_audio/
```

Each JSON contains

- speaker id
- start time
- end time
- transcription

Each RTTM file contains diarization labels.

---

## Browser Frontend Testing

Start server

```bash
python3 frontend/server.py
```

Open browser

```
http://localhost:8000
```

Test scenarios

- Single speaker
- Two speakers
- Three speakers
- Speaker switching
- Silent periods
- Long conversations
- Continuous speech
- Short utterances

Observed

- Live transcription works
- Speaker IDs update correctly
- Browser latency depends on microphone chunks
- Offline and streaming benchmark accuracy is stable
- Live browser performance may vary due to environmental noise and chunk timing

---

# Experimental Results

Final project status

| Test | Result |
|------|--------|
| ECAPA Model Loading | Passed |
| Offline Pipeline | Passed |
| Streaming Pipeline | Passed |
| Unit Tests | 20/20 Passed |
| Offline Accuracy | 100% |
| Streaming Accuracy | 100% |
| Speaker Support | 1–6 Speakers |
| Frontend | Working |
| JSON Output | Working |
| RTTM Output | Working |
| Speaker Audio Export | Working |

---

# Challenges Faced

During development several practical challenges were encountered.

## CAM++ Model

Initially CAM++ was evaluated.

Issues included

- inconsistent embeddings
- unstable speaker assignments
- lower robustness across different recordings

The model was therefore replaced with ECAPA-TDNN.

---

## Threshold Tuning

Speaker clustering depended heavily on threshold values.

Small changes often caused

- over-clustering
- under-clustering
- false speaker creation

Multiple experiments were required before obtaining stable values.

---

## Speaker ID Consistency

Maintaining stable speaker IDs throughout long conversations was challenging.

Additional tuning of the speaker memory and similarity thresholds improved consistency.

---

## Frontend Behaviour

Although benchmark accuracy reached 100%, browser-based live testing occasionally showed temporary speaker switching.

Possible reasons include

- microphone quality
- background noise
- chunk timing
- real-time buffering

This behaviour is currently under further investigation.

---

# Future Improvements

Possible future enhancements include

- Overlapping speaker detection
- Frame-level DER evaluation
- Adaptive similarity thresholds
- GPU inference support
- Automatic speaker naming
- Better browser smoothing
- Dynamic threshold calibration
- WebRTC-based streaming
- Multi-language ASR
- Speaker profile persistence

---

# Conclusion

A complete real-time speaker diarization system was successfully developed using ECAPA-TDNN speaker embeddings, Silero VAD and Sherpa-ONNX ASR.

The system supports both offline and streaming inference while generating speaker-attributed transcriptions, RTTM files, JSON outputs and separated speaker audio.

The final implementation successfully passed all automated tests and achieved:

- 20/20 pytest tests passed
- 100% offline speaker-count accuracy
- 100% streaming speaker-count accuracy
- Successful validation on recordings containing one to six speakers

The project is ready for deployment, further optimisation and integration into larger speech processing systems.






