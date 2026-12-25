"""Speech-to-text with faster-whisper."""
import logging
import time
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

# Speech-to-text with Whisper 
class SpeechTranscriber:
    """Transcribes 16 kHz mono tracks with language forced to Arabic."""

    def __init__(self, size: str = "small") -> None:
        from faster_whisper import WhisperModel
        self.size = size
        self.model = WhisperModel(size, device="cpu", compute_type="int8")

    def run(self, audio_dir: Path, out_dir: Path) -> None:
        """Write one UTF-8 file per track and the transcripts.csv summary."""
        folder = out_dir / "transcripts"
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for path in sorted(audio_dir.glob("*.wav")):
            start = time.time()
            segments, info = self.model.transcribe(str(path), language="ar")
            text = " ".join(s.text.strip() for s in segments)
            (folder / f"{path.stem}.txt").write_text(text, encoding="utf-8")
            rows.append({"track_id": path.stem, "duration_s": round(info.duration, 1),
                         "detected_language": "ar (forced)", "model_size": self.size,
                         "processing_time_s": round(time.time() - start, 1)})
            log.info("Done %s", path.stem)
        pd.DataFrame(rows).to_csv(out_dir / "transcripts.csv", index=False)
