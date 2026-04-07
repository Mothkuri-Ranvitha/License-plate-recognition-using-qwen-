from __future__ import annotations

from typing import Dict, List

from PIL import Image

from lpr_project.models.qwen_ocr import QwenOCRModel


def run_plate_ocr(
    crops: List[Image.Image],
    ocr_model: QwenOCRModel,
    prompt: str,
) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    for crop in crops:
        raw_text = ocr_model.predict_text(crop, prompt=prompt)
        results.append({"raw_text": raw_text})
    return results
