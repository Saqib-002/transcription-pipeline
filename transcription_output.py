import json
from dataclasses import dataclass, asdict
from typing import List, Optional

@dataclass
class TranscriptionSegment:
    """A single timestamped segment of transcribed speech."""
    id: int
    start: float
    end: float
    text: str
    confidence: Optional[float] = None

@dataclass
class TranscriptionResult:
    """Full result returned by the pipeline."""
    job_id: str
    filename: str
    language: str
    duration_seconds: float
    full_text: str
    segments: List[TranscriptionSegment]
    model_used: str
    processing_time_seconds: float
    chunked: bool = False
    chunk_count: int = 1

class TranscriptionOutputService:
    """
    Service that formats and returns the transcription with timestamps per segment.
    """
    
    @staticmethod
    def format_output(result: TranscriptionResult) -> dict:
        """Returns the result as a dictionary (e.g., for JSON API response)."""
        return asdict(result)
        
    @staticmethod
    def print_result(result: TranscriptionResult):
        """Prints the transcription with timestamps per segment."""
        print(f"--- Transcription Output: {result.filename} ---")
        print(f"Detected Language: {result.language}")
        print(f"Total Duration: {result.duration_seconds} seconds")
        print("\n--- Timestamps per Segment ---")
        for seg in result.segments:
            print(f"[{seg.start:05.2f}s - {seg.end:05.2f}s] {seg.text}")
        print("---------------------------------")
