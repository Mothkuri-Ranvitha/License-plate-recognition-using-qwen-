from __future__ import annotations

import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from lpr_project.config import ValidationConfig


class MetaLearningCorrector:
    def __init__(self, config: ValidationConfig, memory_file: Path) -> None:
        self.config = config
        self.memory_file = memory_file
        self.memory = self._load_memory()

    def _load_memory(self) -> Dict[str, int]:
        if not self.memory_file.exists():
            return {}
        try:
            return json.loads(self.memory_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    def save(self) -> None:
        self.memory_file.parent.mkdir(parents=True, exist_ok=True)
        self.memory_file.write_text(
            json.dumps(self.memory, indent=2), encoding="utf-8"
        )

    def is_valid_plate(self, text: str) -> bool:
        normalized = re.sub(r"[^A-Z0-9]", "", text.upper())
        return any(re.fullmatch(pattern, normalized) for pattern in self.config.regex_patterns)

    def normalize(self, text: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", text.upper())

    def _candidate_variations(self, text: str) -> List[str]:
        text = self.normalize(text)
        candidates = {text}
        for idx, char in enumerate(text):
            for alt in self.config.confusion_map.get(char, []):
                candidates.add(text[:idx] + alt + text[idx + 1 :])
            for canonical, confused_chars in self.config.confusion_map.items():
                if char in confused_chars:
                    candidates.add(text[:idx] + canonical + text[idx + 1 :])
        return list(candidates)

    def _memory_match(self, text: str) -> Tuple[Optional[str], float]:
        if not self.memory:
            return None, 0.0
        best_match = None
        best_score = 0.0
        for known_plate, count in self.memory.items():
            similarity = SequenceMatcher(None, text, known_plate).ratio()
            score = similarity + min(count / 20.0, 0.2)
            if score > best_score:
                best_score = score
                best_match = known_plate
        return best_match, best_score

    def correct(self, raw_text: str) -> Dict[str, object]:
        normalized = self.normalize(raw_text)
        variations = self._candidate_variations(normalized)
        valid_candidates = [candidate for candidate in variations if self.is_valid_plate(candidate)]
        best_candidate = normalized
        reason = "raw"
        confidence = 0.55 if normalized else 0.0

        if valid_candidates:
            valid_candidates.sort(
                key=lambda item: (
                    self.memory.get(item, 0),
                    SequenceMatcher(None, normalized, item).ratio(),
                ),
                reverse=True,
            )
            best_candidate = valid_candidates[0]
            reason = "regex+confusion"
            confidence = 0.86

        memory_candidate, memory_score = self._memory_match(best_candidate)
        if memory_candidate and memory_score >= 0.82:
            best_candidate = memory_candidate
            reason = "memory_similarity"
            confidence = max(confidence, min(memory_score, 0.97))

        valid = self.is_valid_plate(best_candidate)
        if valid:
            self.memory[best_candidate] = self.memory.get(best_candidate, 0) + 1
        return {
            "raw_text": normalized,
            "corrected_text": best_candidate,
            "valid": valid,
            "meta_confidence": round(confidence if valid else confidence * 0.75, 4),
            "reason": reason,
        }

    @staticmethod
    def vote(plates: List[str]) -> str:
        filtered = [plate for plate in plates if plate]
        if not filtered:
            return ""
        return Counter(filtered).most_common(1)[0][0]
