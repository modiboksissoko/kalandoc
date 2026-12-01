import logging
from importlib.metadata import version

import numpy as np
from paddleocr import PaddleOCR

logger = logging.getLogger(__name__)

# PaddleOCR 2.x et 3.x n'ont pas la même API : on détecte la version installée
PADDLE_MAJOR = int(version("paddleocr").split(".")[0])


class OCRService:

    def __init__(self):

        if PADDLE_MAJOR >= 3:

            self.ocr = PaddleOCR(
                lang="fr",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=True
            )

        else:

            self.ocr = PaddleOCR(
                lang="fr",
                use_angle_cls=True
            )

        logger.info("PaddleOCR %s prêt", version("paddleocr"))

    def extract(self, image):

        # PaddleOCR attend du BGR (convention OpenCV) ; l'image reçue est en RGB
        image = np.ascontiguousarray(image[:, :, ::-1])

        if PADDLE_MAJOR >= 3:
            self.ocr = PaddleOCR(
                    lang="fr",
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=True,
                    enable_mkldnn=False
                )

    def _extract_v2(self, image):

        result = self.ocr.ocr(
            image,
            cls=True
        )

        extracted_data = []

        if not result:
            return extracted_data

        for page in result:

            if not page:
                continue

            for entry in page:

                bbox = entry[0]
                text = entry[1][0]
                confidence = float(entry[1][1])

                extracted_data.append({

                    "text": text,

                    "bbox": bbox,

                    "confidence": confidence

                })

        return extracted_data

    def _extract_v3(self, image):

        extracted_data = []

        for page in self.ocr.predict(image):

            polys = page.get("rec_polys")

            if polys is None:
                polys = page.get("dt_polys", [])

            for text, confidence, poly in zip(
                page["rec_texts"],
                page["rec_scores"],
                polys
            ):

                extracted_data.append({

                    "text": text,

                    "bbox": np.asarray(poly).tolist(),

                    "confidence": float(confidence)

                })

        return extracted_data
