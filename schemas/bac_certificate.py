from typing import Optional
from pydantic import Field
from schemas.common import CommonFields


class BacCertificate(CommonFields):

    mention: Optional[str] = Field(
        default=None,
        description="Mention au baccalauréat"
    )

    serie: Optional[str] = Field(
        default=None,
        description="Série du baccalauréat"
    )

    annee_obtention: Optional[str] = Field(
        default=None,
        description="Année d'obtention"
    )