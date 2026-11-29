import random
import time
from dotenv import load_dotenv

load_dotenv()

from app.services.flagSmithService import (
    assign_ocr_variant,
    get_confidence_threshold,
    record_grade_outcome,
)


def run_batch(total_submissions: int = 200) -> None:
    threshold = get_confidence_threshold()
    stats = {
        "gemini_vision": {"exposures": 0, "conversions": 0},
        "tesseract_opencv": {"exposures": 0, "conversions": 0},
    }

    print(f"Running {total_submissions} evaluations (threshold={threshold})...")

    for i in range(1, total_submissions + 1):
        submission_id = f"bitmark_eval_{i:04d}"
        variant = assign_ocr_variant(submission_id)

        if variant == "gemini_vision":
            confidence = round(random.uniform(0.72, 0.96), 3)
        else:
            confidence = round(random.uniform(0.55, 0.86), 3)

        bucket = stats.setdefault(variant, {"exposures": 0, "conversions": 0})
        bucket["exposures"] += 1

        if confidence >= threshold:
            bucket["conversions"] += 1
            record_grade_outcome(submission_id, confidence, threshold=threshold)

        time.sleep(0.05)

    time.sleep(2)

    print("\n--- Batch Summary ---")
    for variant, data in stats.items():
        exp = data["exposures"]
        conv = data["conversions"]
        rate = (conv / exp * 100) if exp else 0.0
        print(f"{variant}: {conv}/{exp} high-confidence grades ({rate:.1f}%)")


if __name__ == "__main__":
    run_batch(200)