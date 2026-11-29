import logging
from collections import Counter

from app.schemas.symbol_similarity import (
    BASELINE_MODEL_NAME,
    BASELINE_MODEL_PROFILE,
    BASELINE_MODEL_VERSION,
    BASELINE_PREPROCESSING,
    EmbeddingRecord,
    SymbolSimilarityMatch,
    SymbolSimilarityRequest,
    SymbolSimilarityResponse
)
from app.services.similarity_strategies import CosineSimilarityStrategy, SimilarityStrategy

logger = logging.getLogger(__name__)


def supported(record: EmbeddingRecord) -> bool:
    return (
        (record.model_name, record.model_version, record.model_profile)
        == (BASELINE_MODEL_NAME, BASELINE_MODEL_VERSION, BASELINE_MODEL_PROFILE)
        and record.preprocessing == BASELINE_PREPROCESSING
    )


class SymbolSimilarityService:
    def __init__(self, strategy: SimilarityStrategy | None = None) -> None:
        self._strategy = strategy if strategy is not None else CosineSimilarityStrategy()

    def find_similar_symbols(self, symbol_id: int, request: SymbolSimilarityRequest) -> SymbolSimilarityResponse:
        query = request.query

        if query.symbol_id != symbol_id:
            raise ValueError("Query symbol ID does not match URL")

        if not supported(query):
            raise ValueError("Query must use the real SigLIP2 baseline and its recorded shape preprocessing")

        self._strategy.calculate(query.embedding, query.embedding)

        excluded: Counter[str] = Counter()
        scored: list[tuple[float, EmbeddingRecord]] = []
        seen_symbols: set[int] = set()

        for candidate in sorted(request.candidates, key=lambda record: record.embedding_id, reverse=True):
            if candidate.embedding_id == query.embedding_id and candidate != query:
                raise ValueError("Query embedding ID reused with conflicting evidence")

            if candidate.symbol_id == symbol_id:
                excluded["self"] += 1
                continue

            if not supported(candidate) or candidate.embedding_dimension != query.embedding_dimension:
                excluded["incompatible"] += 1
                continue

            if candidate.symbol_id in seen_symbols:
                excluded["olderEmbedding"] += 1
                continue

            seen_symbols.add(candidate.symbol_id)

            if candidate.input_checksum.lower() == query.input_checksum.lower():
                excluded["queryDuplicate"] += 1
                continue

            try:
                score = self._strategy.calculate(query.embedding, candidate.embedding)
            except ValueError:
                excluded["invalidVector"] += 1
                continue

            scored.append((score, candidate))

        scored.sort(key=lambda item: (-item[0], item[1].symbol_id, item[1].embedding_id))

        unique: list[tuple[float, EmbeddingRecord]] = []
        checksums: set[str] = set()

        for score, candidate in scored:
            checksum = candidate.input_checksum.lower()

            if checksum in checksums:
                excluded["duplicateImage"] += 1
                continue

            checksums.add(checksum)
            unique.append((score, candidate))

        matches = [
            SymbolSimilarityMatch(
                symbolId=record.symbol_id,
                embeddingId=record.embedding_id,
                symbolCode=record.symbol_code,
                inputChecksum=record.input_checksum.lower(),
                similarity=score,
                rank=index
            )
            for index, (score, record) in enumerate(unique[:request.limit], start=1)
        ]

        response = SymbolSimilarityResponse(
            contractVersion=request.contract_version,
            querySymbolId=query.symbol_id,
            queryEmbeddingId=query.embedding_id,
            queryChecksum=query.input_checksum.lower(),
            model=query.model_name,
            modelVersion=query.model_version,
            modelProfile=query.model_profile,
            preprocessing=query.preprocessing,
            similarityMethod=self._strategy.name,
            suppliedCandidates=len(request.candidates),
            comparedSymbols=len(scored),
            uniqueImages=len(unique),
            excluded=dict(sorted(excluded.items())),
            matches=matches
        )

        logger.info(
            "event=symbol_similarity querySymbolId=%s queryEmbeddingId=%s modelVersion=%s method=%s compared=%s returned=%s",
            query.symbol_id, query.embedding_id, query.model_version,
            self._strategy.name, len(scored), len(matches)
        )

        return response