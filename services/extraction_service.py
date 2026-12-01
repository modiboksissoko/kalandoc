from chains.extraction_chain import ExtractionChain

from config import (
    OCR_MIN_CONFIDENCE,
    OCR_MAX_LINES,
    OCR_MAX_CHARS
)

from schemas.registry import SCHEMAS


class ExtractionService:

    def __init__(self):

        self.chain = ExtractionChain()

    def warmup(self):

        self.chain.warmup()

    def supports(self, document_type):
        """Vrai si un schéma d'extraction existe pour ce type de document."""

        return document_type in SCHEMAS

    def extract_document(self, document_type, ocr_data):

        schema = SCHEMAS[document_type]

        ocr_text = self._build_text(ocr_data)

        if not ocr_text.strip():
            return {}

        result = self.chain.extract(
            document_type,
            ocr_text,
            schema
        )

        # Instance Pydantic -> dict (attendu par ValidationService)
        return result.model_dump()

    def _build_text(self, ocr_data):
        """Reconstruit le texte ligne par ligne, dans l'ordre de lecture.

        Le LLM comprend bien mieux « Nom : TRAORE Aminata » sur une ligne
        que des fragments mélangés dans l'ordre de détection de l'OCR.
        """

        items = []

        for entry in ocr_data:

            text = entry["text"].strip()

            if not text or entry["confidence"] < OCR_MIN_CONFIDENCE:
                continue

            xs = [point[0] for point in entry["bbox"]]
            ys = [point[1] for point in entry["bbox"]]

            items.append({
                "text": text,
                "x": min(xs),
                "y": sum(ys) / len(ys),
                "h": max(ys) - min(ys)
            })

        if not items:
            return ""

        # Tolérance verticale adaptée à la taille du texte
        heights = sorted(item["h"] for item in items)
        tolerance = max(heights[len(heights) // 2] * 0.6, 4)

        items.sort(key=lambda item: item["y"])

        lines = []

        for item in items:

            if lines:
                last_y = sum(i["y"] for i in lines[-1]) / len(lines[-1])

                if abs(item["y"] - last_y) <= tolerance:
                    lines[-1].append(item)
                    continue

            lines.append([item])

        text_lines = [
            " ".join(
                i["text"] for i in sorted(line, key=lambda i: i["x"])
            )
            for line in lines[:OCR_MAX_LINES]
        ]

        return "\n".join(text_lines)[:OCR_MAX_CHARS]
