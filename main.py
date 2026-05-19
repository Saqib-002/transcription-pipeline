import os
import time
import uuid
import tempfile
import logging
from pathlib import Path
from typing import List

from file_upload import FileUploadService
from transcribe import TranscriptionService, AudioChunker
from transcription_output import TranscriptionOutputService, TranscriptionResult, TranscriptionSegment

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class TranscriptionPipeline:
    """
    Main file orchestrator where the transcription pipeline is triggered.
    """
    def __init__(self, model_size: str = "base"):
        self.chunker = AudioChunker(chunk_duration_s=600, overlap_s=10)
        self.transcriber = TranscriptionService(model_size=model_size)

    def trigger_pipeline(self, audio_path: str) -> dict:
        t0 = time.time()
        job_id = uuid.uuid4().hex[:8]
        logger.info(f"[{job_id}] Triggering pipeline for: {audio_path}")

        with tempfile.TemporaryDirectory() as tmpdir:
            # Step 1: Accept the audio file
            normalized_path = FileUploadService.accept_file(audio_path, tmpdir)
            
            # Step 2: Transcribe spoken language into text
            total_duration = self.chunker.get_audio_duration(normalized_path)
            chunks = self.chunker.split(normalized_path, tmpdir)
            is_chunked = len(chunks) > 1

            all_segments: List[TranscriptionSegment] = []
            detected_language = "unknown"
            seg_id = 0

            for i, chunk in enumerate(chunks):
                logger.info(f"[{job_id}] Transcribing part {i+1}/{len(chunks)}")
                raw = self.transcriber.transcribe(chunk["path"])

                if i == 0:
                    detected_language = raw.get("language", "unknown")

                offset = chunk["start_offset"]
                overlap_skip = chunk["overlap_start"]

                for seg in raw["segments"]:
                    seg_start_abs = seg["start"] + offset
                    seg_end_abs   = seg["end"]   + offset

                    if seg["start"] < overlap_skip:
                        continue

                    all_segments.append(TranscriptionSegment(
                        id=seg_id,
                        start=round(seg_start_abs, 2),
                        end=round(seg_end_abs, 2),
                        text=seg["text"].strip(),
                        confidence=seg.get("avg_logprob"),
                    ))
                    seg_id += 1

            full_text = " ".join(s.text for s in all_segments)

            # Step 3: Return the transcription with timestamps per segment
            result = TranscriptionResult(
                job_id=job_id,
                filename=Path(audio_path).name,
                language=detected_language,
                duration_seconds=round(total_duration, 2),
                full_text=full_text,
                segments=all_segments,
                model_used=self.transcriber.model_size,
                processing_time_seconds=round(time.time() - t0, 2),
                chunked=is_chunked,
                chunk_count=len(chunks),
            )
            
            # Use output service to format
            TranscriptionOutputService.print_result(result)
            return TranscriptionOutputService.format_output(result)

if __name__ == "__main__":
    # Example trigger for the pipeline
    pipeline = TranscriptionPipeline()
    sample_file = "test_audio.ogg"
    
    if os.path.exists(sample_file):
        pipeline.trigger_pipeline(sample_file)
    else:
        print(f"[{sample_file}] not found. Please provide an audio file to run the pipeline.")
