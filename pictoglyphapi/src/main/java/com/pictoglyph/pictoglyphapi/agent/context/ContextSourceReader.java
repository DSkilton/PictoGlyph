package com.pictoglyph.pictoglyphapi.agent.context;

import com.fasterxml.jackson.databind.JsonNode;
import com.pictoglyph.pictoglyphapi.entities.core.Language;
import com.pictoglyph.pictoglyphapi.entities.core.Place;
import com.pictoglyph.pictoglyphapi.entities.core.Symbol;
import com.pictoglyph.pictoglyphapi.ingestion.research.ResearchSourceRecordRepository;
import com.pictoglyph.pictoglyphapi.repositories.core.LanguageRepository;
import com.pictoglyph.pictoglyphapi.repositories.core.PlaceRepository;
import com.pictoglyph.pictoglyphapi.repositories.core.SymbolRepository;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Component;

import java.util.List;
import java.util.Optional;

@Component
@RequiredArgsConstructor
class ContextSourceReader {
    private final SymbolRepository symbols;
    private final LanguageRepository languages;
    private final PlaceRepository places;
    private final ResearchSourceRecordRepository records;

    Optional<ContextSource> read(ContextTarget target, long id) {
        return switch (target) {
            case SYMBOL -> symbols.findById(id).map(Symbol::getMeta).flatMap(this::source);
            case LANGUAGE -> languages.findById(id).map(Language::getNotes).flatMap(this::source);
            case PLACE -> places.findById(id).map(Place::getMeta).flatMap(this::source);
            case ARTEFACT, INSCRIPTION -> records.findById(id)
                    .filter(record -> target.name().equals(record.getRecordType()))
                    .map(record -> new ContextSource(record.getSourceUrl(), record.getArchaeologicalContext(), record.getRawRecord()));
            case SCRIPT, TRANSLATION_KEY -> Optional.empty();
        };
    }

    private Optional<ContextSource> source(JsonNode metadata) {
        for (String key : List.of("sourceReference", "sourceUrl", "source_url", "apiUrl")) {
            var reference = metadata.path(key);
            if (reference.isTextual() && ContextSource.recorded(reference.asText())) {
                return Optional.of(new ContextSource(reference.asText(), metadata, metadata.path("sourceItem")));
            }
        }
        return Optional.empty();
    }
}
