import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import api

from services.model_service import ModelService
from services.quality_service import QualityService
from services.classification_service import ClassificationService
from services.ocr_service import OCRService
from services.extraction_service import ExtractionService
from services.validation_service import ValidationService
from services.id_photo_service import IdPhotoService

from core.document_processor import DocumentProcessor

from config import CORS_ORIGINS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Tout est chargé une seule fois, au démarrage du serveur."""

    # Chargement des modèles
    model_service = ModelService()
    model_service.load_models()

    # Initialisation des services
    quality_service = QualityService(model_service)

    classification_service = ClassificationService(
        model_service
    )

    ocr_service = OCRService()

    extraction_service = ExtractionService()

    validation_service = ValidationService()

    id_photo_service = IdPhotoService(model_service)

    # Charge le LLM en mémoire (la 1re requête ne paie pas le chargement)
    extraction_service.warmup()

    # Orchestrateur
    processor = DocumentProcessor(
        quality_service,
        classification_service,
        ocr_service,
        extraction_service,
        validation_service,
        id_photo_service
    )

    app.state.document_processor = processor

    yield


def create_app():

    app = FastAPI(
        title="Doc Analyzer",
        lifespan=lifespan
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_methods=["*"],
        allow_headers=["*"]
    )

    app.include_router(api)

    return app


app = create_app()


if __name__ == "__main__":

    import uvicorn

    # Pas de reload : il rechargerait tous les modèles à chaque modification
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=5000
    )
