package com.pictoglyph.pictoglyphapi.agent;

import com.pictoglyph.pictoglyphapi.agent.tools.LanguageCandidateTool;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class CandidateRankingTest {
    private AgentResult investigate(Evidence... items) {
        AgentTool tool = new AgentTool() {
            public String getName() { return "test"; }
            public List<Evidence> execute(AgentContext context) { return List.of(items); }
        };
        return new ContextAgent(List.of(tool)).investigate(AgentContext.builder().symbolId(5L).build());
    }

    private Evidence vote(long id, double confidence) {
        return new Evidence(LanguageCandidateTool.VOTE, "vote", confidence, List.of("prediction:4"), id, false);
    }

    @Test
    void separatesCandidatesAndLimitsRepeatedContext() {
        var support = new Evidence("place", "link", 0.8, List.of("language_place:1"), 2L, false);
        var against = new Evidence("challenge", "conflict", 1, List.of("observation:1"), 1L, true);
        var background = new Evidence("archive", "general", 1);
        var result = investigate(background, vote(1, 0.51), vote(2, 0.49), support, support, against);
        var ranked = result.hypotheses();
        assertThat(ranked).extracting(Hypothesis::candidateLanguageId).containsExactly(2L, 1L);
        assertThat(ranked.getFirst().confidence()).isEqualTo(investigate(support, vote(2, 0.49)).hypotheses().getFirst().confidence());
        assertThat(ranked.getFirst().supportingEvidence()).allMatch(e -> e.candidateLanguageId() == 2);
        assertThat(ranked.getLast().contradictingEvidence()).containsExactly(against);
        assertThat(ranked.getLast().supportingEvidence()).containsExactly(vote(1, 0.51));
    }

    @Test
    void noCandidateWithoutAPredictionAndNoUntraceableVote() {
        var context = new Evidence("place", "link", 1, List.of("place:1"), 2L, false);
        assertThat(investigate(context).hypotheses().getFirst().confidence()).isZero();
        assertThatThrownBy(() -> new Evidence("source", "guess", 1, List.of(), 2L, false))
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> vote(1, Double.NaN)).isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    void tiesHaveStablePresentationOrder() {
        var ranked = investigate(vote(8, 0.5), vote(3, 0.5)).hypotheses();
        assertThat(ranked).extracting(Hypothesis::candidateLanguageId).containsExactly(3L, 8L);
        assertThat(ranked).extracting(Hypothesis::confidence).containsOnly(0.5);
    }
}
