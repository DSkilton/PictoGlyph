package com.pictoglyph.pictoglyphapi.agent.tools;

import com.pictoglyph.pictoglyphapi.agent.AgentContext;
import com.pictoglyph.pictoglyphapi.agent.AgentTool;
import com.pictoglyph.pictoglyphapi.agent.Evidence;
import com.pictoglyph.pictoglyphapi.ingestion.research.ResearchImageAssetRepository;
import com.pictoglyph.pictoglyphapi.ingestion.research.ResearchSourceRecord;
import com.pictoglyph.pictoglyphapi.ingestion.research.ResearchSourceRecordRepository;
import com.pictoglyph.pictoglyphapi.repositories.core.LanguagePlaceRepository;
import com.pictoglyph.pictoglyphapi.repositories.core.RouteStopRepository;
import com.pictoglyph.pictoglyphapi.repositories.core.SymbolRepository;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Component;
import org.springframework.transaction.annotation.Transactional;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

@Component
@RequiredArgsConstructor
public class RecordedGraphTool implements AgentTool {
    private final SymbolRepository symbols;
    private final LanguagePlaceRepository places;
    private final RouteStopRepository stops;
    private final ResearchImageAssetRepository assets;
    private final ResearchSourceRecordRepository records;

    public String getName() {
        return "Recorded relationships";
    }

    @Transactional(readOnly = true)
    public List<Evidence> execute(AgentContext context) {
        List<Evidence> result = new ArrayList<>();
        for (var key : context.sources().stream().distinct().toList()) {
            records.findBySourceIdAndRecordKey(key.sourceId(), key.recordKey()).ifPresentOrElse(
                    record -> result.add(describe(record, List.of(), "Requested comparison")),
                    () -> result.add(background("No local record for " + key.sourceId() + " " + key.recordKey(), List.of())));
        }
        if (context.symbolId() == null) return result;
        var symbol = symbols.findById(context.symbolId()).orElse(null);
        if (symbol == null) return result;
        var origin = "symbol:" + symbol.getId();
        if (symbol.getMeta() != null) {
            String checksum = symbol.getMeta().path("imageChecksum").asText("");
            if (checksum.matches("[a-fA-F0-9]{64}")) {
                for (var asset : assets.findTop20ByChecksumSha256OrderByIdAsc(checksum.toLowerCase(Locale.ROOT))) {
                    result.add(describe(asset.getResearchSourceRecord(), List.of(origin, "research_image_asset:" + asset.getId()),
                            "Same image bytes"));
                }
            }
        }
        var language = symbol.getLanguage();
        if (language == null) return result;
        var head = List.of(origin, "language:" + language.getId());
        result.add(background("Recorded language " + language.getName(), head));
        for (var link : places.findTop20ByLanguage_IdOrderByIdAsc(language.getId())) {
            var place = link.getPlace();
            var path = extend(head, "language_place:" + link.getId(), "place:" + place.getId());
            result.add(background("Language associated with " + place.getName(), path));
            for (var stop : stops.findTop10ByPlace_IdOrderByIdAsc(place.getId())) {
                var route = stop.getTradeRoute();
                result.add(background("Route " + route.getName() + " calls at " + place.getName(),
                        extend(path, "route_stop:" + stop.getId(), "trade_route:" + route.getId())));
            }
        }
        return result;
    }

    private Evidence describe(ResearchSourceRecord record, List<String> path, String link) {
        String ref = "research_source_record:" + record.getId();
        var trace = extend(path, ref);
        String summary = link + " · " + record.getSourceId() + " " + record.getRecordKey() + " · " + record.getRecordType();
        var material = record.getArchaeologicalContext().path("material");
        if (material.isTextual() && !material.asText().isBlank()) {
            trace.add(ref + "#/archaeological_context/material");
            summary += " · material " + material.asText();
        }
        return background(summary, trace);
    }

    private static ArrayList<String> extend(List<String> path, String... steps) {
        var copy = new ArrayList<>(path);
        copy.addAll(List.of(steps));
        return copy;
    }

    private Evidence background(String description, List<String> trace) {
        return new Evidence(getName(), description, 0, trace, null, false);
    }
}
