package com.pictoglyph.pictoglyphapi.repositories.core;

import com.pictoglyph.pictoglyphapi.entities.core.RouteStop;
import org.springframework.data.jpa.repository.EntityGraph;
import org.springframework.data.jpa.repository.JpaRepository;

import java.util.List;

public interface RouteStopRepository extends JpaRepository<RouteStop, Long> {
    @EntityGraph(attributePaths = "tradeRoute")
    List<RouteStop> findTop10ByPlace_IdOrderByIdAsc(Long placeId);
}
