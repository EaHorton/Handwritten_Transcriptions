#!/usr/bin/env python3
"""Transcribe one document with the same pipeline used by ai_vision.py."""

import argparse
import os
import time
from pathlib import Path
from typing import Optional

from openai import OpenAI

from ai_vision import (
    TokenTracker,
    load_api_key,
    save_transcription,
    save_usage_summary,
    save_verification_report,
    transcribe_image,
    verify_transcription_with_ai_vision,
)
from hallucination_detector import HallucinationDetector


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for a single-document run."""
    parser = argparse.ArgumentParser(
        description="Transcribe one handwritten image with the AI vision pipeline."
    )
    parser.add_argument(
        "image",
        type=Path,
        help="Path to the one image to process.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", "gpt-4o"),
        help="OpenAI vision model (default: OPENAI_MODEL or gpt-4o)",
    )
    parser.add_argument(
        "--verification-model",
        default=os.getenv("OPENAI_VERIFICATION_MODEL"),
        help="Model for verification (default: same as --model)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("ocr_results_ai_vision"),
        help="Directory for the transcription and verification output.",
    )
    parser.add_argument(
        "--max-image-size",
        type=int,
        default=2048,
        help="Maximum width or height sent to the API (default: 2048)",
    )
    return parser.parse_args()


def main() -> int:
    """Run the complete AI vision pipeline for one image."""
    args = parse_args()
    image_path = args.image.expanduser().resolve()

    if args.max_image_size <= 0:
        print("Error: --max-image-size must be greater than zero.")
        return 2
    if not image_path.is_file():
        print(f"Error: image file not found: {image_path}")
        return 2
    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        print(
            f"Error: unsupported image type {image_path.suffix or '[none]'}; "
            f"supported types: {', '.join(sorted(IMAGE_EXTENSIONS))}"
        )
        return 2

    try:
        api_key = load_api_key()
    except ValueError as exc:
        print(f"Error: {exc}")
        return 2

    base_dir = Path(__file__).parent
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = base_dir / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    client = OpenAI(api_key=api_key)
    tracker = TokenTracker()
    detector = HallucinationDetector()
    verification_model = args.verification_model or args.model
    start_time = time.time()

    print("Starting AI Vision OCR processing for one document...")
    print(f"Source image: {image_path}")
    print(f"Output directory: {output_dir}")

    transcribed_text, analysis_results = transcribe_image(
        str(image_path),
        client,
        tracker,
        detector,
        model=args.model,
        max_image_size=(args.max_image_size, args.max_image_size),
    )

    verification_report: Optional[str] = None
    if not transcribed_text.startswith("[ERROR:"):
        print("Running verification pass...")
        verification_report = verify_transcription_with_ai_vision(
            str(image_path),
            transcribed_text,
            client,
            tracker,
            model=verification_model,
            max_image_size=(args.max_image_size, args.max_image_size),
        )

    if analysis_results["needs_review"]:
        print("Quality issues detected; preserving text and marking it for review:")
        for reason in analysis_results["review_reasons"]:
            print(f"  - {reason}")
        transcribed_text = detector.clean_hallucinations(transcribed_text)

    output_file = save_transcription(
        str(image_path),
        transcribed_text,
        str(output_dir),
        analysis_results,
    )
    verification_file = None
    if verification_report is not None:
        verification_file = save_verification_report(
            str(image_path),
            verification_report,
            str(output_dir),
        )

    if output_file:
        print(f"Saved transcription: {output_file}")
    else:
        print("Error: could not save transcription.")
        return 1
    if verification_file:
        print(f"Saved verification: {verification_file}")

    save_usage_summary(tracker, str(output_dir), [str(image_path)])
    print(f"Elapsed time: {time.time() - start_time:.1f} seconds")
    print(
        f"Usage summary: {output_dir / 'summaries' / 'usage_summary.txt'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
