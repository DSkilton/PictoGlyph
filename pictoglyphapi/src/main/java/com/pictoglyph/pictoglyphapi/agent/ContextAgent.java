package com.pictoglyph.pictoglyphapi.agent;

import com.pictoglyph.pictoglyphapi.agent.tools.LanguageCandidateTool;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Service;

import java.util.Comparator;
import java.util.List;
import java.util.stream.Collectors;

@Service
@RequiredArgsConstructor
public class ContextAgent {
    private final List<AgentTool> tools;

    public AgentResult investigate(AgentContext context) {
        var evidence = tools.stream().flatMap(tool -> tool.execute(context).stream())
                .sorted(Comparator.comparingDouble(Evidence::confidence).reversed()
                        .thenComparing(Evidence::source).thenComparing(Evidence::description)).toList();
        var candidates = evidence.stream().filter(e -> e.candidateLanguageId() != null)
                .collect(Collectors.groupingBy(Evidence::candidateLanguageId));
        var ranked = candidates.entrySet().stream()
                .filter(group -> group.getValue().stream().anyMatch(ContextAgent::isPrediction))
                .map(group -> rank(group.getKey(), group.getValue()))
                .sorted(Comparator.comparingDouble(Hypothesis::confidence).reversed()
                        .thenComparing(Hypothesis::candidateLanguageId)).toList();
        if (ranked.isEmpty()) {
            ranked = List.of(Hypothesis.builder().conclusion("Most likely interpretation requires further evidence.")
                    .confidence(0).supportingEvidence(List.of()).contradictingEvidence(List.of()).build());
        }
        return new AgentResult(ranked, evidence);
    }

    private static boolean isPrediction(Evidence evidence) {
        return LanguageCandidateTool.VOTE.equals(evidence.source()) && !evidence.contradicts();
    }

    private static Hypothesis rank(long id, List<Evidence> evidence) {
        var supporting = evidence.stream().filter(e -> !e.contradicts()).toList();
        var conflicting = evidence.stream().filter(Evidence::contradicts).toList();
        double vote = supporting.stream().filter(ContextAgent::isPrediction).mapToDouble(Evidence::confidence).max().orElseThrow();
        double support = supporting.stream().filter(e -> !isPrediction(e)).mapToDouble(Evidence::confidence).max().orElse(0);
        double conflict = conflicting.stream().mapToDouble(Evidence::confidence).max().orElse(0);
        double score = (vote + (1 - vote) * 0.10 * support) * (1 - 0.10 * conflict);
        return new Hypothesis("Candidate language " + id + " for expert review", score, supporting, conflicting, id);
    }
}
