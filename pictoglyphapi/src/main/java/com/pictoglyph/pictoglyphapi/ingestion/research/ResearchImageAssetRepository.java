package com.pictoglyph.pictoglyphapi.ingestion.research;

import org.springframework.data.jpa.repository.JpaRepository;

import java.util.Optional;
import java.util.List;
import org.springframework.data.jpa.repository.EntityGraph;

public interface ResearchImageAssetRepository extends JpaRepository<ResearchImageAsset, Long> {

	Optional<ResearchImageAsset> findByResearchSourceRecord_IdAndAssetKey(Long recordId, String assetKey);
    @EntityGraph(attributePaths = "researchSourceRecord")
    List<ResearchImageAsset> findTop20ByChecksumSha256OrderByIdAsc(String checksum);
}
