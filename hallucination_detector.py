"""Conservative quality checks for AI-generated image transcriptions."""

from pathlib import Path
import re
from typing import Any, Dict, List

from PIL import Image


class HallucinationDetector:
    """Identify transcriptions that should receive human review."""

    def detect_repetition(self, text: str) -> List[str]:
        """Find suspicious repeated lines or long consecutive phrases."""
        findings: List[str] = []
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        run_length = 1
        for previous, current in zip(lines, lines[1:]):
            if current == previous:
                run_length += 1
            else:
                if run_length >= 3:
                    findings.append(
                        f"A line is repeated {run_length} consecutive times."
                    )
                run_length = 1
        if run_length >= 3:
            findings.append(f"A line is repeated {run_length} consecutive times.")

        words = re.findall(r"\S+", text.lower())
        for size in (8, 12, 16):
            repeated = False
            for index in range(len(words) - size * 2 + 1):
                if words[index:index + size] == words[index + size:index + size * 2]:
                    repeated = True
                    break
            if repeated:
                findings.append(
                    f"A consecutive phrase of at least {size} words is repeated."
                )
                break
        return findings

    def analyze_text(self, text: str, image_path: str) -> Dict[str, Any]:
        reasons: List[str] = []
        quality_metrics: Dict[str, float] = {"dpi": 0.0}
        width = height = 0

        try:
            with Image.open(Path(image_path)) as image:
                dpi = image.info.get("dpi", (0, 0))
                if isinstance(dpi, tuple):
                    quality_metrics["dpi"] = float(dpi[0] or 0)
                else:
                    quality_metrics["dpi"] = float(dpi or 0)
                width, height = image.size
        except (OSError, TypeError, ValueError) as exc:
            reasons.append(f"Could not inspect source image: {exc}")

        if not text.strip():
            reasons.append("The model returned no visible text.")
        if width and height and min(width, height) < 600:
            reasons.append("The source image has a short dimension below 600 pixels.")
        if 0 < quality_metrics["dpi"] < 150:
            reasons.append("The source image reports less than 150 DPI.")
        if "[ERROR:" in text:
            reasons.append("The transcription contains a processing error.")
        repetition_findings = self.detect_repetition(text)
        reasons.extend(repetition_findings)

        return {
            "needs_review": bool(reasons),
            "review_reasons": reasons,
            "repetition_findings": repetition_findings,
            "quality_metrics": quality_metrics,
            "text_length": len(text),
        }

    def clean_hallucinations(self, text: str) -> str:
        """Leave uncertain text unchanged; review flags must not destroy evidence."""
        return text
