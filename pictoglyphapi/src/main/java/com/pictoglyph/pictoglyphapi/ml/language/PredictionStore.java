package com.pictoglyph.pictoglyphapi.ml.language;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.pictoglyph.pictoglyphapi.entities.core.Prediction;
import com.pictoglyph.pictoglyphapi.entities.core.Symbol;
import com.pictoglyph.pictoglyphapi.repositories.core.*;
import lombok.RequiredArgsConstructor;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;

import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

import static com.pictoglyph.pictoglyphapi.ml.language.LanguagePredictionClient.invalidResponse;

@Service
@RequiredArgsConstructor
public class PredictionStore {
    private final SymbolRepository symbols;
    private final LanguageRepository languages;
    private final ModelVersionRepository versions;
    private final PredictionRepository predictions;
    private final ObjectMapper mapper;

    Symbol requireSymbol(long id) {
        return symbols.findById(id).orElseThrow(() -> new ResponseStatusException(HttpStatus.NOT_FOUND, "Unknown symbol"));
    }

    @Transactional
    public PredictionView save(long id, String image, LanguagePredictionClient.Ranking ranking) {
        var symbol = requireSymbol(id);
        if (!image.equals(symbol.getImagePath())) {
            throw new ResponseStatusException(HttpStatus.CONFLICT, "The image changed during prediction");
        }
        var model = versions.findById(ranking.versionId()).filter(v -> v.getVersion().equals(ranking.version()))
                .orElseThrow(LanguagePredictionClient::invalidResponse);
        Map<Long, Long> evidence = ranking.candidates().stream()
                .flatMap(c -> c.symbolIds().stream().map(s -> Map.entry(s, c.languageId())))
                .collect(Collectors.toMap(Map.Entry::getKey, Map.Entry::getValue));
        var supporting = symbols.findAllById(evidence.keySet());
        if (supporting.size() != evidence.size() || supporting.stream()
                .anyMatch(s -> !s.getLanguage().getId().equals(evidence.get(s.getId())))) {
            throw invalidResponse();
        }
        var best = ranking.candidates().getFirst();
        var language = languages.findById(best.languageId()).orElseThrow(LanguagePredictionClient::invalidResponse);
        var record = Prediction.builder().symbol(symbol).language(language).modelVersion(model)
                .score(best.score()).details(mapper.valueToTree(ranking)).build();
        return PredictionView.from(predictions.saveAndFlush(record));
    }

    @Transactional(readOnly = true)
    public List<PredictionView> history(long id) {
        requireSymbol(id);
        return predictions.findBySymbol_IdOrderByCreatedAtDescIdDesc(id).stream().map(PredictionView::from).toList();
    }
}
