"""Request/response models for the FastAPI service.

Field aliases keep the canonical scikit-learn names (including the slash in
``od280/od315_of_diluted_wines``) while the Python attribute names stay valid identifiers.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from wine_classifier.config import FEATURE_NAMES


def _attr(name: str) -> str:
    return name.replace("/", "_")


class WineFeatures(BaseModel):
    """The 13 chemical measurements of one wine sample. All must be finite and >= 0."""

    model_config = ConfigDict(
        populate_by_name=True,
        extra="forbid",
        json_schema_extra={
            "example": {
                "alcohol": 13.05,
                "malic_acid": 1.77,
                "ash": 2.10,
                "alcalinity_of_ash": 17.0,
                "magnesium": 107,
                "total_phenols": 3.00,
                "flavanoids": 3.00,
                "nonflavanoid_phenols": 0.28,
                "proanthocyanins": 2.03,
                "color_intensity": 5.04,
                "hue": 0.88,
                "od280/od315_of_diluted_wines": 3.35,
                "proline": 885,
            }
        },
    )

    alcohol: float = Field(ge=0, allow_inf_nan=False)
    malic_acid: float = Field(ge=0, allow_inf_nan=False)
    ash: float = Field(ge=0, allow_inf_nan=False)
    alcalinity_of_ash: float = Field(ge=0, allow_inf_nan=False)
    magnesium: float = Field(ge=0, allow_inf_nan=False)
    total_phenols: float = Field(ge=0, allow_inf_nan=False)
    flavanoids: float = Field(ge=0, allow_inf_nan=False)
    nonflavanoid_phenols: float = Field(ge=0, allow_inf_nan=False)
    proanthocyanins: float = Field(ge=0, allow_inf_nan=False)
    color_intensity: float = Field(ge=0, allow_inf_nan=False)
    hue: float = Field(ge=0, allow_inf_nan=False)
    od280_od315_of_diluted_wines: float = Field(
        ge=0, allow_inf_nan=False, alias="od280/od315_of_diluted_wines"
    )
    proline: float = Field(ge=0, allow_inf_nan=False)

    def ordered(self) -> list[float]:
        return [getattr(self, _attr(n)) for n in FEATURE_NAMES]


class PredictionResponse(BaseModel):
    cultivar_id: int = Field(description="Predicted cultivar: 0, 1 or 2")
    cultivar_label: str
    probabilities: dict[str, float] = Field(description="P(cultivar) keyed by class id")
    confidence: float
    warnings: list[str] = []
    model_name: str


class BatchRequest(BaseModel):
    samples: list[WineFeatures] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None
    version: str
