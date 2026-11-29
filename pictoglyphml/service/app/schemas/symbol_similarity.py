from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

MAX_CANDIDATES = 2000
MAX_DIMENSION = 4096
MAX_RESULTS = 100

BASELINE_MODEL_NAME = "siglip2"
BASELINE_MODEL_VERSION = "google/siglip2-base-patch16-naflex"
BASELINE_MODEL_PROFILE = "SIGLIP_BASELINE_V1"

BASELINE_PREPROCESSING = {
    "shapePreprocessing": True,
    "grayscale": True,
    "gaussianBlurRadius": 1.2,
    "edgeDetection": "FIND_EDGES",
    "autocontrast": True,
    "inverted": True,
    "normalization": "l2"
}

PositiveId = Annotated[int, Field(strict=True, gt=0)]
Checksum = Annotated[str, StringConstraints(pattern=r"^[0-9a-fA-F]{64}$")]
Text = Annotated[str, StringConstraints(min_length=1, max_length=256)]
VectorValue = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Vector = Annotated[list[VectorValue], Field(min_length=1, max_length=MAX_DIMENSION)]


class SimilarityContract(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid", allow_inf_nan=False)


class EmbeddingRecord(SimilarityContract):
    symbol_id: PositiveId = Field(alias="symbolId")
    embedding_id: PositiveId = Field(alias="embeddingId")
    symbol_code: Text = Field(alias="symbolCode")
    input_checksum: Checksum = Field(alias="inputChecksum")
    model_name: Text = Field(alias="modelName")
    model_version: Text = Field(alias="modelVersion")
    model_profile: Text = Field(alias="modelProfile")
    embedding_dimension: int = Field(alias="embeddingDimension", strict=True, ge=1, le=MAX_DIMENSION)
    preprocessing: dict[str, Any]
    embedding: Vector

    @model_validator(mode="after")
    def validate_dimension(self):
        if len(self.embedding) != self.embedding_dimension:
            raise ValueError("Embedding dimension does not match vector length")
        return self


class SymbolSimilarityRequest(SimilarityContract):
    contract_version: str = Field(default="1.0", alias="contractVersion")
    query: EmbeddingRecord
    candidates: list[EmbeddingRecord] = Field(max_length=MAX_CANDIDATES)
    limit: int = Field(default=10, strict=True, ge=1, le=MAX_RESULTS)

    @model_validator(mode="after")
    def validate_request(self):
        if self.contract_version != "1.0":
            raise ValueError("Unsupported similarity contract version")

        ids = [candidate.embedding_id for candidate in self.candidates]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate candidate embedding IDs")

        return self


class SymbolSimilarityMatch(SimilarityContract):
    symbol_id: PositiveId = Field(alias="symbolId")
    embedding_id: PositiveId = Field(alias="embeddingId")
    symbol_code: str = Field(alias="symbolCode")
    input_checksum: Checksum = Field(alias="inputChecksum")
    similarity: float = Field(ge=-1, le=1)
    rank: PositiveId


class SymbolSimilarityResponse(SimilarityContract):
    contract_version: str = Field(alias="contractVersion")
    query_symbol_id: PositiveId = Field(alias="querySymbolId")
    query_embedding_id: PositiveId = Field(alias="queryEmbeddingId")
    query_checksum: Checksum = Field(alias="queryChecksum")
    model: str
    model_version: str = Field(alias="modelVersion")
    model_profile: str = Field(alias="modelProfile")
    preprocessing: dict[str, Any]
    similarity_method: str = Field(alias="similarityMethod")
    supplied_candidates: int = Field(alias="suppliedCandidates")
    compared_symbols: int = Field(alias="comparedSymbols")
    unique_images: int = Field(alias="uniqueImages")
    excluded: dict[str, int]
    matches: list[SymbolSimilarityMatch]