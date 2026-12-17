package com.pictoglyph.pictoglyphapi.dataset;

import com.pictoglyph.pictoglyphapi.dataset.api.DatasetPreparationResponse;
import com.pictoglyph.pictoglyphapi.dataset.api.DatasetPreparationSourceResponse;
import com.pictoglyph.pictoglyphapi.entities.dataset.DatasetPreparation;
import com.pictoglyph.pictoglyphapi.entities.dataset.DatasetPreparationSourceResult;
import com.pictoglyph.pictoglyphapi.entities.dataset.DatasetPreparationSourceRetryAttempt;
import com.pictoglyph.pictoglyphapi.entities.dataset.DatasetPreparationSymbol;
import com.pictoglyph.pictoglyphapi.entities.enums.DatasetReadinessStatus;
import com.pictoglyph.pictoglyphapi.entities.enums.IngestionReviewStatus;
import com.pictoglyph.pictoglyphapi.entities.enums.IngestionStatus;
import com.pictoglyph.pictoglyphapi.ingestion.api.ApiIngestionResultResponse;
import com.pictoglyph.pictoglyphapi.repositories.dataset.DatasetPreparationRepository;
import com.pictoglyph.pictoglyphapi.repositories.dataset.DatasetPreparationSourceResultRepository;
import com.pictoglyph.pictoglyphapi.repositories.dataset.DatasetPreparationSourceRetryAttemptRepository;
import com.pictoglyph.pictoglyphapi.repositories.dataset.DatasetPreparationSymbolRepository;
import com.pictoglyph.pictoglyphapi.repositories.ingestion.IngestionReviewItemRepository;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.time.LocalDateTime;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;

import static com.pictoglyph.pictoglyphapi.utils.Constants.SOURCE_TYPE_API;

@Service
@RequiredArgsConstructor
public class DatasetPreparationService {

	private final DatasetPreparationRepository datasetPreparationRepository;
	private final DatasetPreparationSourceResultRepository sourceResultRepository;
	private final DatasetPreparationSymbolRepository datasetPreparationSymbolRepository;
	private final IngestionReviewItemRepository ingestionReviewItemRepository;
	private final DatasetPreparationSourceRetryAttemptRepository retryAttemptRepository;

	@Transactional(readOnly = true)
	public List<DatasetPreparationSourceResponse> listSources(Long datasetPreparationId) {
		findPreparation(datasetPreparationId);

		return sourceResultRepository
				.findAllByDatasetPreparationIdOrderByIdAsc(datasetPreparationId)
				.stream()
				.map(DatasetPreparationSourceResponse::from)
				.toList();
	}

	private DatasetPreparationSourceResult findRetryableSourceEntity(Long datasetPreparationId, Long sourceResultId) {
		DatasetPreparation preparation = findPreparation(datasetPreparationId);

		if (preparation.getIngestionCompletedAt() == null) {
			throw new IllegalStateException("Dataset ingestion must be completed before sources can be retried");
		}

		if (preparation.getStatus() != DatasetReadinessStatus.RETRY_REQUIRED) {
			throw new IllegalStateException("Dataset must be RETRY_REQUIRED before a source can be retried");
		}

		DatasetPreparationSourceResult sourceResult = sourceResultRepository
				.findByIdAndDatasetPreparation_Id(sourceResultId, datasetPreparationId)
				.orElseThrow(() ->
						new IllegalArgumentException("No dataset source found for id: " + sourceResultId)
				);

		if (sourceResult.getIngestionStatus() != IngestionStatus.FAILED) {
			throw new IllegalStateException("Only failed dataset sources can be retried");
		}

		return sourceResult;
	}

	@Transactional(readOnly = true)
	public DatasetPreparationSourceResponse getRetryableSource(Long datasetPreparationId, Long sourceResultId) {
		DatasetPreparationSourceResult sourceResult = findRetryableSourceEntity(datasetPreparationId, sourceResultId);
		return DatasetPreparationSourceResponse.from(sourceResult);
	}

	@Transactional
	public DatasetPreparationSourceRetryAttempt recordRetrySuccess(Long datasetPreparationId, Long sourceResultId, ApiIngestionResultResponse result, LocalDateTime startedAt, LocalDateTime completedAt) {
		if (result == null) {
			throw new IllegalArgumentException("Retry ingestion result is required");
		}

		if (result.status() == IngestionStatus.FAILED) {
			throw new IllegalArgumentException("A failed retry result cannot be recorded as successful");
		}

		DatasetPreparationSourceResult sourceResult = findRetryableSourceEntity(datasetPreparationId, sourceResultId);

		int attemptNumber = nextRetryAttemptNumber(sourceResultId);

		sourceResult.setIngestionJobId(result.ingestionJobId());
		sourceResult.setSourceType(normaliseSourceType(result.sourceType()));
		sourceResult.setSourceName(normaliseSourceName(result.sourceName()));
		sourceResult.setSourcePath(result.sourcePath());
		sourceResult.setIngestionStatus(result.status());
		sourceResult.setImportedCount(result.importedCount());
		sourceResult.setSkippedCount(result.skippedCount());
		sourceResult.setManualProcessingCount(result.manualProcessingCount());
		sourceResult.setErrorMessage(null);

		sourceResultRepository.save(sourceResult);

		recordImportedSymbols(sourceResult.getDatasetPreparation(), result.createdSymbolIds());

		DatasetPreparationSourceRetryAttempt attempt = DatasetPreparationSourceRetryAttempt.builder()
				.sourceResult(sourceResult)
				.attemptNumber(attemptNumber)
				.ingestionJobId(result.ingestionJobId())
				.ingestionStatus(result.status())
				.importedCount(result.importedCount())
				.skippedCount(result.skippedCount())
				.manualProcessingCount(result.manualProcessingCount())
				.startedAt(startedAt)
				.completedAt(completedAt)
				.build();

		return retryAttemptRepository.save(attempt);
	}

	@Transactional
	public DatasetPreparationSourceRetryAttempt recordRetryFailure(Long datasetPreparationId, Long sourceResultId, String errorMessage, LocalDateTime startedAt, LocalDateTime completedAt) {
		DatasetPreparationSourceResult sourceResult = findRetryableSourceEntity(datasetPreparationId, sourceResultId);

		int attemptNumber = nextRetryAttemptNumber(sourceResultId);

		String safeErrorMessage = errorMessage == null || errorMessage.isBlank()
				? "Source retry failed"
				: errorMessage.trim();

		sourceResult.setIngestionStatus(IngestionStatus.FAILED);
		sourceResult.setErrorMessage(safeErrorMessage);

		sourceResultRepository.save(sourceResult);

		DatasetPreparationSourceRetryAttempt attempt = DatasetPreparationSourceRetryAttempt.builder()
				.sourceResult(sourceResult)
				.attemptNumber(attemptNumber)
				.ingestionStatus(IngestionStatus.FAILED)
				.importedCount(0)
				.skippedCount(0)
				.manualProcessingCount(0)
				.errorMessage(safeErrorMessage)
				.startedAt(startedAt)
				.completedAt(completedAt)
				.build();

		return retryAttemptRepository.save(attempt);
	}

	private int nextRetryAttemptNumber(Long sourceResultId) {
		long existingAttempts = retryAttemptRepository.countBySourceResult_Id(sourceResultId);

		return Math.toIntExact(existingAttempts + 1);
	}

	@Transactional
	public void recordReviewedSymbolForIngestionJob(Long ingestionJobId, Long symbolId) {
		if (ingestionJobId == null) {
			throw new IllegalArgumentException("Ingestion job id is required");
		}

		if (symbolId == null) {
			throw new IllegalArgumentException("Symbol id job id is required");
		}

		List<DatasetPreparationSourceResult> sourceResults = sourceResultRepository.findAllByIngestionJobId(ingestionJobId);

		for (DatasetPreparationSourceResult sourceResult : sourceResults) {
			DatasetPreparation preparation = sourceResult.getDatasetPreparation();

			if (preparation == null) {
				continue;
			}

			recordImportedSymbols(preparation, List.of(symbolId));
		}
	}

	@Transactional
	public DatasetPreparationSourceResult recordProfileIngestionResult(Long datasetPreparationId, Long apiSourceProfileId, Long languageId, ApiIngestionResultResponse result) {
		requireProfileContext(apiSourceProfileId, languageId);

		DatasetPreparationSourceResult sourceResult = recordIngestionResult(datasetPreparationId, result);

		sourceResult.setApiSourceProfileId(apiSourceProfileId);
		sourceResult.setLanguageId(languageId);

		return sourceResultRepository.save(sourceResult);
	}

	@Transactional
	public DatasetPreparationSourceResult recordProfileSourceFailure(Long datasetPreparationId, Long apiSourceProfileId, Long languageId, String sourceName, String sourcePath, String errorMessage){
		requireProfileContext(apiSourceProfileId, languageId);

		DatasetPreparationSourceResult sourceResult = recordSourceFailure(datasetPreparationId, SOURCE_TYPE_API, sourceName, sourcePath, errorMessage);

		sourceResult.setApiSourceProfileId(apiSourceProfileId);
		sourceResult.setLanguageId(languageId);

		return sourceResultRepository.save(sourceResult);
	}

	private void requireProfileContext(Long apiSourceProfileId, Long languageId) {
		if (apiSourceProfileId == null || apiSourceProfileId <= 0) {
			throw new IllegalArgumentException("A valid API source profile id is required");
		}

		if (languageId == null || languageId <= 0) {
			throw new IllegalArgumentException("A valid language id is required");
		}
	}

	@Transactional
	public DatasetPreparationResponse create(String name) {
		if (name == null || name.isBlank()) {
			throw new IllegalArgumentException("Dataset preparation name is required");
		}

		DatasetPreparation preparation = DatasetPreparation.builder()
				.name(name.trim())
				.status(DatasetReadinessStatus.INGESTING)
				.statusReason("Dataset sources are being ingested")
				.build();

		DatasetPreparation saved = datasetPreparationRepository.save(preparation);

		return DatasetPreparationResponse.from(saved);
	}

	@Transactional(readOnly = true)
	public DatasetPreparationResponse get(Long datasetPreparationId) {
		return DatasetPreparationResponse.from(findPreparation(datasetPreparationId));
	}

	private DatasetPreparation findPreparation(Long datasetPreparationId) {
		if (datasetPreparationId == null || datasetPreparationId <= 0) {
			throw new IllegalArgumentException("A valid dataset preparation id is required");
		}

		return datasetPreparationRepository.findById(datasetPreparationId)
				.orElseThrow(() ->
						new IllegalArgumentException("No dataset preparation found for id " + datasetPreparationId));
	}

	@Transactional
	public DatasetPreparationSourceResult recordIngestionResult(Long datasetPreparationId, ApiIngestionResultResponse result) {
		if (result == null) {
			throw new IllegalArgumentException("Ingestion result is required");
		}

		DatasetPreparation preparation = findPreparation(datasetPreparationId);

		ensureStillIngesting(preparation);

		DatasetPreparationSourceResult sourceResult = findOrCreateSourceResult(preparation, result);

		recordImportedSymbols(preparation, result.createdSymbolIds());

		/*
		 * Deliberately DO NOT change the overall
		 * dataset readiness here.
		 *
		 * Maya may require review, but Egyptian,
		 * Coptic, Cuneiform, etc. still need to run.
		 */
		return sourceResult;
	}

	private DatasetPreparationSourceResult findOrCreateSourceResult(DatasetPreparation preparation, ApiIngestionResultResponse result) {
		if (result.ingestionJobId() != null) {
			var existing = sourceResultRepository.findByDatasetPreparationIdAndIngestionJobId(preparation.getId(), result.ingestionJobId());

			if (existing.isPresent()) {
				return existing.get();
			}
		}

		DatasetPreparationSourceResult sourceResult = DatasetPreparationSourceResult.builder()
				.datasetPreparation(preparation)
				.ingestionJobId(result.ingestionJobId())
				.sourceType(normaliseSourceType(result.sourceType()))
				.sourceName(normaliseSourceName(result.sourceName()))
				.sourcePath(result.sourcePath())
				.ingestionStatus(result.status())
				.importedCount(result.importedCount())
				.skippedCount(result.skippedCount())
				.manualProcessingCount(result.manualProcessingCount())
				.build();

		return sourceResultRepository.save(sourceResult);
	}

	private void recordImportedSymbols(DatasetPreparation preparation, List<Long> symbolIds) {
		if (symbolIds == null || symbolIds.isEmpty()) {
			return;
		}

		for (Long symboldId : symbolIds) {
			if (symboldId == null) {
				continue;
			}

			boolean exists = datasetPreparationSymbolRepository.existsByDatasetPreparationIdAndSymbolId(preparation.getId(), symboldId);

			if (exists) {
				continue;
			}

			DatasetPreparationSymbol datasetSymbol = DatasetPreparationSymbol.builder()
					.datasetPreparation(preparation)
					.symbolId(symboldId)
					.build();

			datasetPreparationSymbolRepository.save(datasetSymbol);
		}
	}

	@Transactional
	public DatasetPreparationSourceResult recordSourceFailure(Long datasetPreparationId, String sourceType, String sourceName, String sourcePath, String errorMessage) {
		DatasetPreparation preparation = findPreparation(datasetPreparationId);

		ensureStillIngesting(preparation);

		if (sourceName == null || sourceName.isBlank()) {
			throw new IllegalArgumentException("Source name is required");
		}

		DatasetPreparationSourceResult sourceResult = DatasetPreparationSourceResult.builder()
				.datasetPreparation(preparation)
				.sourceType(normaliseSourceType(sourceType))
				.sourceName(sourceName.trim())
				.sourcePath(sourcePath)
				.ingestionStatus(IngestionStatus.FAILED)
				.importedCount(0)
				.skippedCount(0)
				.manualProcessingCount(0)
				.errorMessage(errorMessage)
				.build();

		return sourceResultRepository.save(sourceResult);
	}

	@Transactional
	public DatasetPreparationResponse completeIngestion(Long datasetPreparationId) {
		DatasetPreparation preparation = findPreparation(datasetPreparationId);

		preparation.markIngestionComplete();

		datasetPreparationRepository.save(preparation);

		validateInternal(preparation);

		return DatasetPreparationResponse.from(preparation);
	}

	private void validateInternal(DatasetPreparation preparation) {
		preparation.markValidating();

		datasetPreparationRepository.save(preparation);

		List<DatasetPreparationSourceResult> sourceResults = sourceResultRepository
				.findAllByDatasetPreparationIdOrderByIdAsc(preparation.getId());

		if (sourceResults.isEmpty()) {
			preparation.markRetryRequired("No ingestion source results have been recorded");
			datasetPreparationRepository.save(preparation);
			return;
		}

		boolean failedSource = sourceResults.stream()
				.anyMatch(sourceResult ->
						sourceResult.getIngestionStatus() == IngestionStatus.FAILED
				);

		if (failedSource) {
			preparation.markRetryRequired(
					"One or more data sources failed and require retry"
			);

			datasetPreparationRepository.save(preparation);
			return;
		}

		long pendingReviewCount = countPendingReviewItems(sourceResults);

		if (pendingReviewCount > 0) {
			preparation.markReviewRequired(pendingReviewCount + " ingestion item(s) require human review");

			datasetPreparationRepository.save(preparation);
			return;
		}

		long symbolCount = datasetPreparationSymbolRepository.countByDatasetPreparationId(preparation.getId());

		if (symbolCount == 0) {
			preparation.markRetryRequired("Dataset contains no imported symbols");

			datasetPreparationRepository.save(preparation);
			return;
		}

		preparation.markReadyForMl();

		datasetPreparationRepository.save(preparation);
	}

	@Transactional
	public DatasetPreparationResponse revalidate(Long datasetPreparationId) {
		DatasetPreparation preparation = findPreparation(datasetPreparationId);

		if (preparation.getIngestionCompletedAt() == null) {
			throw new IllegalStateException("Dataset ingestion must be completed before validation");
		}

		validateInternal(preparation);

		return DatasetPreparationResponse.from(preparation);
	}

	@Transactional
	public void revalidateForIngestionJob(Long ingestionJobId) {
		if (ingestionJobId == null) {
			return;
		}

		List<DatasetPreparationSourceResult> sourceResults = sourceResultRepository
				.findAllByIngestionJobId(ingestionJobId);

		Set<Long> processedDatasetsIds = new HashSet<>();

		for (DatasetPreparationSourceResult sourceResult : sourceResults) {
			DatasetPreparation preparation = sourceResult.getDatasetPreparation();

			if (preparation == null || preparation.getId() == null) {
				continue;
			}

			if (!processedDatasetsIds.add(preparation.getId())) {
				continue;
			}

			if (preparation.getIngestionCompletedAt() == null) {
				continue;
			}

			if (preparation.getStatus() == DatasetReadinessStatus.EXCLUDED) {
				continue;
			}

			validateInternal(preparation);
		}
	}

	@Transactional
	public DatasetPreparationResponse exclude(Long datasetPreparationId, String reason) {
		DatasetPreparation preparation = findPreparation(datasetPreparationId);

		preparation.exclude(reason);

		DatasetPreparation saved = datasetPreparationRepository.save(preparation);

		return DatasetPreparationResponse.from(saved);
	}

	private long countPendingReviewItems(List<DatasetPreparationSourceResult> sourceResults) {
		return sourceResults.stream()
				.map(DatasetPreparationSourceResult::getIngestionJobId)
				.filter(Objects::nonNull).mapToLong(ingestionJobId ->
						ingestionReviewItemRepository.countByIngestionJob_IdAndStatus(ingestionJobId, IngestionReviewStatus.PENDING))
				.sum();
	}

	private String normaliseSourceType(String sourceType) {
		if (sourceType == null || sourceType.isBlank()) {
			return "UNKNOWN";
		}

		return sourceType.trim();
	}

	private String normaliseSourceName(String sourceName) {
		if (sourceName == null || sourceName.isBlank()) {
			return "Unnamed source";
		}

		return sourceName.trim();
	}

	private void ensureStillIngesting(DatasetPreparation preparation) {
		if (preparation.getIngestionCompletedAt() != null) {
			throw new IllegalStateException("Cannot record new ingestion results after dataset ingestion has completed");
		}

		if (preparation.getStatus() != DatasetReadinessStatus.INGESTING) {
			throw new IllegalStateException("Dataset preparation is not ingesting");
		}
	}
}
