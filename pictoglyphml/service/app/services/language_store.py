import hashlib
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from app.schemas.language import LanguagePrediction, LanguageRequest
from app.services.language_embedding import ENCODER, read_sample
from app.services.language_index import LanguageIndex

LABELLED_SYMBOLS = """
    SELECT s.id, s.language_id, s.image_path
    FROM symbol s JOIN language l ON l.id = s.language_id
    WHERE s.image_path IS NOT NULL AND trim(s.image_path) <> ''
"""


class IndexMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    version: str = Field(pattern=r"^language-knn-[a-f0-9]{32}$")
    created_at: datetime
    encoder: Literal[ENCODER] = ENCODER
    metric: Literal["rmse"] = "rmse"
    voting: Literal["inverse-distance-v1"] = "inverse-distance-v1"
    neighbours: int = Field(ge=1)
    selection: Literal["explicit-symbols", "all-labelled"] = "all-labelled"
    samples: int = Field(ge=1)
    skipped: dict[str, int]
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class LanguageModel:
    model_version_id: int
    metadata: IndexMetadata
    index: LanguageIndex
    image_root: Path

    def predict(self, request: LanguageRequest) -> LanguagePrediction:
        query = read_sample(request.image_path, self.image_root)
        candidates = self.index.rank(query, request.symbol_id, self.metadata.neighbours, request.top_k)
        return LanguagePrediction(model_version_id=self.model_version_id, model_version=self.metadata.version, candidates=candidates)


@dataclass(frozen=True)
class LanguageStore:
    directory: Path
    image_root: Path
    dsn: str = field(repr=False)

    @classmethod
    def configured(cls):
        directory = os.environ["PICTOGLYPH_LANGUAGE_INDEX"]
        images = os.environ["PICTOGLYPH_IMAGE_STORAGE_ROOT"]
        dsn = os.environ["PICTOGLYPH_LANGUAGE_DSN"]
        if not directory.strip() or not images.strip() or not dsn.strip() or not Path(images).is_dir():
            raise ValueError("A valid image root, index directory and PostgreSQL DSN are required")
        return cls(Path(directory).resolve(), Path(images).resolve(), dsn)

    def connect(self):
        import psycopg

        return psycopg.connect(self.dsn, connect_timeout=5)

    def train(self, neighbours: int = 5, train_ids: list[int] | None = None) -> LanguageModel:
        if neighbours < 1:
            raise ValueError("At least one neighbour is required")
        query = LABELLED_SYMBOLS
        params = ()
        selection = "all-labelled"
        if train_ids is not None:
            if not train_ids or len(set(train_ids)) != len(train_ids) or any(i < 1 or i >= 2**63 for i in train_ids):
                raise ValueError("Training requires a nonempty list of distinct positive symbol IDs")
            query += " AND s.id = ANY(%s)"
            params = (train_ids,)
            selection = "explicit-symbols"
        with self.connect() as db:
            rows = db.execute(query + " ORDER BY s.id", params).fetchall()
        if train_ids is not None and len(rows) != len(train_ids):
            raise ValueError("Missing or unlabelled training symbol")
        index, skipped = LanguageIndex.build(rows, self.image_root)
        if train_ids is not None and skipped["invalid"]:
            raise ValueError("Unreadable image in training selection")
        self.directory.mkdir(parents=True, exist_ok=True)
        version = f"language-knn-{uuid4().hex}"
        archive = self.directory / f"{version}.npz"
        manifest = self.directory / f"{version}.tmp"
        with archive.open("xb") as stream:
            np.savez_compressed(stream, vectors=index.vectors, language_ids=index.language_ids,
                                symbol_ids=index.symbol_ids, digests=index.digests)
        try:
            with archive.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            metadata = IndexMetadata(version=version, created_at=datetime.now(timezone.utc), neighbours=neighbours,
                                     selection=selection, samples=len(index.symbol_ids), skipped=skipped, sha256=digest)
            manifest.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
            with self.connect() as db:
                row = db.execute("INSERT INTO model_version (version, created_at, notes) VALUES (%s, %s, %s) RETURNING id",
                                 (version, metadata.created_at, metadata.model_dump_json())).fetchone()
        except Exception:
            archive.unlink(missing_ok=True)
            manifest.unlink(missing_ok=True)
            raise
        manifest.replace(self.directory / "metadata.json")
        return LanguageModel(row[0], metadata, index, self.image_root)

    def load(self) -> LanguageModel:
        metadata = IndexMetadata.model_validate_json((self.directory / "metadata.json").read_bytes())
        with self.connect() as db:
            row = db.execute("SELECT id, notes FROM model_version WHERE version = %s", (metadata.version,)).fetchone()
        if row is None or row[1] != metadata.model_dump(mode="json"):
            raise ValueError("Language index does not match the registered model version")
        with (self.directory / f"{metadata.version}.npz").open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != metadata.sha256:
                raise ValueError("Language index checksum mismatch")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as data:
                index = LanguageIndex(**data)
        if len(index.symbol_ids) != metadata.samples:
            raise ValueError("Language index sample count mismatch")
        return LanguageModel(row[0], metadata, index, self.image_root)
