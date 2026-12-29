package com.pictoglyph.pictoglyphapi.agent.tools;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.pictoglyph.pictoglyphapi.agent.AgentContext;
import com.pictoglyph.pictoglyphapi.agent.AgentTool;
import com.pictoglyph.pictoglyphapi.agent.Evidence;
import com.pictoglyph.pictoglyphapi.ml.language.LanguagePredictionClient.Ranking;
import com.pictoglyph.pictoglyphapi.ml.language.LanguagePredictionClient;
import com.pictoglyph.pictoglyphapi.repositories.core.LanguagePlaceRepository;
import com.pictoglyph.pictoglyphapi.repositories.core.LanguageRepository;
import com.pictoglyph.pictoglyphapi.repositories.core.PredictionRepository;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Component;
import org.springframework.transaction.annotation.Transactional;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

@Component
@RequiredArgsConstructor
public class LanguageCandidateTool implements AgentTool {
    public static final String VOTE = "Language neighbours";
    private final PredictionRepository predictions;
    private final LanguageRepository languages;
    private final LanguagePlaceRepository associations;
    private final ObjectMapper mapper;
    private final List<CandidateContext> contextualTools;

    public interface CandidateContext {
        List<Evidence> evaluate(long symbolId, long languageId);
    }

    public String getName() {
        return VOTE;
    }

    @Transactional(readOnly = true)
    public List<Evidence> execute(AgentContext context) {
        if (context.symbolId() == null) return List.of();
        var row = predictions.findFirstBySymbol_IdOrderByCreatedAtDescIdDesc(context.symbolId()).orElse(null);
        if (row == null || row.getDetails() == null) return List.of();
        Ranking ranking;
        try {
            ranking = mapper.treeToValue(row.getDetails(), Ranking.class);
        } catch (JsonProcessingException e) {
            return List.of();
        }
        if (!LanguagePredictionClient.valid(ranking, context.symbolId())
                || !Objects.equals(row.getModelVersion().getId(), ranking.versionId())
                || !Objects.equals(row.getModelVersion().getVersion(), ranking.version())
                || !Objects.equals(row.getLanguage().getId(), ranking.candidates().getFirst().languageId())
                || !Objects.equals(row.getScore(), ranking.candidates().getFirst().score())) return List.of();
        List<Evidence> evidence = new ArrayList<>();
        for (var candidate : ranking.candidates()) {
            long id = candidate.languageId();
            var language = languages.findById(id).orElse(null);
            if (language == null) continue;
            var path = new ArrayList<>(List.of("symbol:" + context.symbolId(), "prediction:" + row.getId(),
                    "model_version:" + ranking.versionId(), "language:" + id));
            candidate.symbolIds().forEach(symbol -> path.add("symbol:" + symbol));
            evidence.add(new Evidence(VOTE, language.getName() + " has " + candidate.symbolIds().size()
                    + " supporting neighbours with nearest distance " + candidate.distance(),
                    candidate.score(), path, id, false));
            if (context.placeId() != null) {
                associations.findByLanguage_IdAndPlace_Id(id, context.placeId()).ifPresent(link -> {
                    Integer value = link.getConfidence();
                    if (value != null && value > 0 && value <= 100) {
                        evidence.add(new Evidence("Recorded language and place", language.getName() + " is recorded at "
                                + link.getPlace().getName(), value / 100.0, List.of("language:" + id,
                                "language_place:" + link.getId(), "place:" + context.placeId()), id, false));
                    }
                });
            }
            for (var tool : contextualTools) evidence.addAll(tool.evaluate(context.symbolId(), id));
        }
        return evidence;
    }
}
