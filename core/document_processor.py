import logging
import threading
import time

logger = logging.getLogger(__name__)


class DocumentProcessor:

    def __init__(
        self,
        quality_service,
        classification_service,
        ocr_service,
        extraction_service,
        validation_service,
        id_photo_service
    ):

        self.quality_service = quality_service
        self.classification_service = classification_service
        self.ocr_service = ocr_service
        self.extraction_service = extraction_service
        self.validation_service = validation_service
        self.id_photo_service = id_photo_service

        # Un document à la fois : Keras, PaddleOCR et Ollama se partagent le CPU,
        # et plusieurs requêtes simultanées ralentiraient tout le monde.
        self._lock = threading.Lock()

    def process(self, model_image, original_image):

        with self._lock:
            return self._process(model_image, original_image)

    def check_id_photo(self, model_image):

        with self._lock:
            return self.id_photo_service.check_validity(model_image)

    def _process(self, model_image, original_image):

        timings = {}

        # 1. Vérification de la qualité
        start = time.perf_counter()

        quality = self.quality_service.check_quality(model_image)

        timings["quality"] = self._ms(start)

        if not quality["is_good"]:
            return {
                "quality": "bad",
                "message": "Document de mauvaise qualité",
                "quality_score": quality["score"]
            }

        # 2. Classification du document
        start = time.perf_counter()

        classification = self.classification_service.classify(
            model_image
        )

        timings["classification"] = self._ms(start)

        document_type = classification["document_type"]

        if not classification["recognized"]:
            return {
                "quality": "good",
                "quality_score": quality["score"],
                "type": document_type,
                "message": "Type de document non reconnu",
                "classification_confidence": classification["confidence"],
                "best_guess": classification["best_guess"]
            }

        # Pas de schéma d'extraction pour ce type : inutile de lancer OCR + LLM
        if not self.extraction_service.supports(document_type):
            return {
                "quality": "good",
                "quality_score": quality["score"],
                "type": document_type,
                "classification_confidence": classification["confidence"],
                "message": "Aucune extraction disponible pour ce type de document"
            }

        # 3. Extraction OCR
        start = time.perf_counter()

        ocr_data = self.ocr_service.extract(original_image)

        timings["ocr"] = self._ms(start)

        if not ocr_data:
            return {
                "quality": "good",
                "type": document_type,
                "error": "Aucun texte détecté"
            }

        # 4. Extraction des informations avec LangChain
        start = time.perf_counter()

        try:
            extracted_data = self.extraction_service.extract_document(
                document_type,
                ocr_data
            )

        except Exception:
            # On garde la classification : l'utilisateur pourra saisir à la main
            logger.exception("Échec de l'extraction LLM")

            return {
                "quality": "good",
                "quality_score": quality["score"],
                "type": document_type,
                "classification_confidence": classification["confidence"],
                "error": "Échec de l'extraction des informations"
            }

        timings["extraction"] = self._ms(start)

        # 5. Validation des informations
        validation = self.validation_service.validate(
            extracted_data
        )

        # 6. Résultat final
        return {
            "quality": "good",
            "quality_score": quality["score"],
            "type": document_type,
            "classification_confidence": classification["confidence"],
            "data": extracted_data,
            "validation": validation,
            "timings_ms": timings
        }

    @staticmethod
    def _ms(start):

        return int((time.perf_counter() - start) * 1000)
