import os
import uuid
import logging
from typing import List, Optional
import ffmpeg
import torch
import whisper

logger = logging.getLogger(__name__)

class AudioChunker:
    """Splits long audio into chunks so Whisper don't give times out errors."""
    def __init__(self, chunk_duration_s: int = 600, overlap_s: int = 10):
        self.chunk_duration_s = chunk_duration_s
        self.overlap_s = overlap_s

    def get_audio_duration(self, path: str) -> float:
        probe = ffmpeg.probe(path)
        return float(probe["format"]["duration"])

    def split(self, normalized_wav: str, output_dir: str) -> List[dict]:
        duration = self.get_audio_duration(normalized_wav)
        if duration <= self.chunk_duration_s:
            return [{"path": normalized_wav, "start_offset": 0.0,
                     "end_offset": duration, "overlap_start": 0.0}]

        chunks = []
        start = 0.0
        while start < duration:
            end = min(start + self.chunk_duration_s, duration)
            chunk_path = os.path.join(output_dir, f"chunk_{uuid.uuid4().hex}.wav")
            (
                ffmpeg
                .input(normalized_wav, ss=start, t=(end - start))
                .output(chunk_path, acodec="copy")
                .overwrite_output()
                .run(quiet=True)
            )
            overlap_start = self.overlap_s if start > 0 else 0.0
            chunks.append({
                "path": chunk_path,
                "start_offset": start,
                "end_offset": end,
                "overlap_start": overlap_start,
            })
            start = end - self.overlap_s
            if start >= duration:
                break

        return chunks

class TranscriptionService:
    """
    Service that transcribes spoken language into text using Whisper.
    """
    def __init__(self, model_size: str = "base", device: Optional[str] = None):
        self.model_size = model_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading Whisper '{model_size}' on {self.device}…")
        self.model = whisper.load_model(model_size, device=self.device)
        logger.info("Whisper model ready.")

    def transcribe(self, path: str) -> dict:
        """Run Whisper transcription on an audio file."""
        result = self.model.transcribe(
            path,
            verbose=False,
            word_timestamps=False,
            temperature=0.0,
        )
        return result
