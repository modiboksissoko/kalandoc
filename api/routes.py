import logging

from fastapi import APIRouter, Depends, File, Request, UploadFile
from fastapi.responses import JSONResponse
from PIL import UnidentifiedImageError

from config import MAX_CONTENT_LENGTH
from utils.image_utils import prepare_image

logger = logging.getLogger(__name__)

api = APIRouter()


def get_processor(request: Request):

    return request.app.state.document_processor


def error_response(status_code, message):

    # Même format que l'ancienne API Flask : {"error": "..."}
    return JSONResponse(
        status_code=status_code,
        content={"error": message}
    )


def read_upload(file):
    """Lit le fichier envoyé. Retourne (octets, None) ou (None, réponse d'erreur)."""

    if not file.filename:

        return None, error_response(400, "Nom de fichier invalide")

    # Lecture limitée : refuse les fichiers trop gros sans tout charger
    image_bytes = file.file.read(MAX_CONTENT_LENGTH + 1)

    if not image_bytes:

        return None, error_response(400, "Fichier vide")

    if len(image_bytes) > MAX_CONTENT_LENGTH:

        return None, error_response(413, "Fichier trop volumineux")

    return image_bytes, None


# `def` (et non `async def`) : FastAPI exécute la fonction dans un thread,
# donc l'inférence ne bloque pas le serveur.
@api.post("/checkdoc/")
def check_document(
    file: UploadFile = File(...),
    processor=Depends(get_processor)
):

    image_bytes, error = read_upload(file)

    if error:
        return error

    try:

        image_array, model_image = prepare_image(
            image_bytes
        )

        result = processor.process(
            model_image=model_image,
            original_image=image_array
        )

        return result

    except UnidentifiedImageError:

        return error_response(400, "Le fichier n'est pas une image valide")

    except Exception:

        logger.exception(
            "Erreur lors du traitement documentaire"
        )

        return error_response(500, "Erreur interne de traitement")


@api.post("/upload/")
def upload_id_photo(
    file: UploadFile = File(...),
    processor=Depends(get_processor)
):
    """Validation de la photo d'identité (ancienne route conservée)."""

    image_bytes, error = read_upload(file)

    if error:
        return error

    try:

        _, model_image = prepare_image(
            image_bytes
        )

        result = processor.check_id_photo(model_image)

        # Format de l'ancienne API : {"prediction": "good" | "bad"}
        return {
            "prediction": "good" if result["is_valid"] else "bad",
            "score": result["score"]
        }

    except UnidentifiedImageError:

        return error_response(400, "Le fichier n'est pas une image valide")

    except Exception:

        logger.exception(
            "Erreur lors de la validation de la photo d'identité"
        )

        return error_response(500, "Erreur interne de traitement")


@api.get("/health")
def health():

    return {"status": "ok"}
