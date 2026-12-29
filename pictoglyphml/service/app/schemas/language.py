from pydantic import BaseModel, ConfigDict, Field


class LanguageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    image_path: str = Field(min_length=1, max_length=4096, pattern=r"\S")
    top_k: int = Field(default=3, ge=1, le=50)
    symbol_id: int | None = Field(default=None, gt=0, le=2**63 - 1)


class LanguageCandidate(BaseModel):
    language_id: int = Field(gt=0)
    score: float = Field(ge=0, le=1)
    distance: float = Field(ge=0, le=1)
    symbol_ids: list[int] = Field(min_length=1)


class LanguagePrediction(BaseModel):
    model_version_id: int = Field(gt=0)
    model_version: str
    candidates: list[LanguageCandidate] = Field(min_length=1)
