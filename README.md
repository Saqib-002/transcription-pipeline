# Modular Audio Transcription Pipeline

A production-ready, modular speech-to-text pipeline built with Python, FFmpeg, and OpenAI's open-source Whisper model. It is designed to handle variable audio formats, process extremely long recordings without memory exhaustion, and output highly structured data ready for downstream consumption.

---

## 🏗️ Architecture & Separation of Concerns

The pipeline is split into four distinct modules to enforce a clean separation of concerns:

```
volga-assessment/
│
├── file_upload.py          # Ingestion & Normalization Layer (FFmpeg)
├── transcribe.py           # Speech-to-Text Layer (Whisper & AudioChunker)
├── transcription_output.py  # Structured Data Modeling (Dataclasses)
├── main.py                 # Core Pipeline Orchestration & Stitching
└── README.md               # Architecture Documentation
```

1. **`file_upload.py` (Ingestion Layer)**: Validates input file containers and leverages FFmpeg to normalize any audio codec into a unified standard: `16,000 Hz sample rate, single-channel (mono), 16-bit PCM WAV (pcm_s16le)`.
2. **`transcribe.py` (Inference & Chunking Layer)**: Leverages OpenAI's Whisper model (with automatic CUDA/GPU acceleration and CPU fallback) and houses the `AudioChunker` class to slice large files.
3. **`transcription_output.py` (Representation Layer)**: Models output data using strongly-typed Python `@dataclass` objects (`TranscriptionSegment` and `TranscriptionResult`), making them easily serializable into JSON.
4. **`main.py` (Orchestrator)**: Triggers the workflow steps, manages system temporary directories for secure disk cleaning, translates chunk-relative timestamps into absolute global timeline offsets, and handles boundary overlap deduplication.

---

## ⚡ Core Engineering Decisions

### 1. Unified Audio Standardization (Format Ingestion)
Instead of forcing the speech model to support arbitrary codecs and containers (like `.mp3`, `.m4a`, or browser-native `.webm`), we use FFmpeg to normalize files upfront in milliseconds. 
* **Mono Downmixing** cuts data size and downstream processing by 50%.
* **16 kHz Resampling** matches Whisper's exact training criteria to prevent unnecessary runtime downsampling.
* **pcm_s16le Encoding** yields raw, uncompressed bytes that can be loaded straight into Intel/AMD/ARM registers with zero decoder overhead.

### 2. High-Capacity Chunking (Long-File Management)
Whisper is designed for 30-second context frames. Processing very long files directly causes PyTorch tensor Out-of-Memory (OOM) errors and recursive attention drift (hallucinations).
* **Sliding Window Chunking**: We segment files into 10-minute chunks with a **10-second overlap** using fast codec copies (`acodec="copy"`) to avoid cutting off words at boundaries.
* **Context Reset**: Feeding independent 10-minute blocks completely resets Whisper's internal context prompt, eliminating accumulated formatting drift.
* **Absolute Stitching**: The orchestrator maps segment offsets back to the global timeline and discards duplicates falling within the overlap region:
  ```python
  if seg["start"] < overlap_skip:
      continue
  ```

### 3. Deterministic Inference (`temperature=0.0`)
We enforce **Greedy Search Decoding** by setting `temperature=0.0`. 
* **Consistency**: Guarantees identical, predictable transcriptions across repeated runs (crucial for enterprise testing).
* **Mitigates Hallucinations**: Stops the model from making creative guesses during long silences or background hiss, prompting the model to cleanly halt or skip silent segments.

---

## 🚀 Quick Start

### 1. Installation
Install FFmpeg on your host system (e.g., via `choco install ffmpeg` on Windows, or `brew install ffmpeg` on macOS) and install python dependencies:

```bash
pip install openai-whisper ffmpeg-python torch
```

### 2. Run the Pipeline
Execute the main orchestrator script to transcribe an audio file:

```bash
python main.py
```
