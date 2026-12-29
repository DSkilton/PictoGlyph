package com.pictoglyph.pictoglyphapi.repositories.core;

import com.pictoglyph.pictoglyphapi.entities.core.Prediction;
import org.springframework.data.jpa.repository.EntityGraph;
import org.springframework.data.jpa.repository.JpaRepository;

import java.util.List;
import java.util.Optional;

public interface PredictionRepository extends JpaRepository<Prediction, Long> {

    @EntityGraph(attributePaths = {"language", "modelVersion"})
    List<Prediction> findBySymbol_IdOrderByCreatedAtDescIdDesc(Long symbolId);

    @EntityGraph(attributePaths = {"language", "modelVersion"})
    Optional<Prediction> findFirstBySymbol_IdOrderByCreatedAtDescIdDesc(Long symbolId);
}
