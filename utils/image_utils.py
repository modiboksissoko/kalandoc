import numpy as np
import tensorflow as tf

from PIL import Image, ImageOps
from io import BytesIO


def prepare_image(image_bytes, target_size=(256, 256)):

    image = Image.open(
        BytesIO(image_bytes)
    )

    # Corrige l'orientation des photos de téléphone (métadonnées EXIF)
    image = ImageOps.exif_transpose(image).convert("RGB")

    image_array = np.array(image)

    model_image = tf.image.resize(
        image_array,
        target_size
    )

    model_image = model_image / 255.0

    model_image = tf.expand_dims(
        model_image,
        axis=0
    )

    return image_array, model_image
