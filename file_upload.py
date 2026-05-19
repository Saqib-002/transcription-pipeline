import os
import uuid
import logging
from pathlib import Path
import ffmpeg

logger = logging.getLogger(__name__)

class FileUploadService:
    """
    Service that accepts an audio file (e.g., MP3 or webm).
    Validates the format and normalizes it to a standard 16 kHz mono WAV
    suitable for downstream processing.
    """
    SUPPORTED_EXTENSIONS = {
        ".wav", ".mp3", ".mp4", ".m4a", ".ogg",
        ".flac", ".webm", ".aac", ".opus", ".wma",
    }

    @classmethod
    def accept_file(cls, input_path: str, output_dir: str) -> str:
        """
        Accepts the audio file, validates, and normalizes it.
        Returns the path to the normalized audio file.
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"File not found: {input_path}")
            
        ext = Path(input_path).suffix.lower()
        if ext not in cls.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported format '{ext}'. "
                f"Supported: {', '.join(cls.SUPPORTED_EXTENSIONS)}"
            )

        output_path = os.path.join(output_dir, f"normalized_{uuid.uuid4().hex}.wav")
        logger.info(f"Accepting and normalizing {ext} → WAV: {input_path}")

        try:
            (
                ffmpeg
                .input(input_path)
                .output(
                    output_path,
                    ar=16000,
                    ac=1,
                    acodec="pcm_s16le",
                )
                .overwrite_output()
                .run(quiet=True)
            )
        except ffmpeg.Error as e:
            raise RuntimeError(f"ffmpeg conversion failed: {e.stderr.decode()}") from e

        logger.info(f"File accepted and normalized → {output_path}")
        return output_path
