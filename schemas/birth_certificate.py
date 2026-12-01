from typing import Optional
from pydantic import Field
from schemas.common import CommonFields


class BirthCertificate(CommonFields):

    numero_acte: Optional[str] = Field(
        default=None,
        description="Numéro de l'acte de naissance"
    )