package com.pictoglyph.pictoglyphapi.agent.context;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;

class ContextCueTest {
    private final ObjectMapper mapper = new ObjectMapper();

    @Test
    void extractsExplicitUsesAndKeepsDifferentInterpretations() {
        var source = mapper.createObjectNode().put("culture", "Catalogue grouping A").put("objectName", "Funerary inscription");
        source.putArray("context_type").add("TRADE").add("religious").add("Unknown").add("not recorded");

        var cues = ContextCue.read(source);

        assertThat(cues).extracting(ContextCue::type)
                .containsExactly(ContextType.TRADE, ContextType.RELIGIOUS, ContextType.FUNERARY, ContextType.CULTURAL);
        assertThat(cues).allSatisfy(cue -> {
            assertThat(cue.confidence()).isBetween(0.0, 1.0);
            assertThat(cue.description()).isNotBlank();
        });
        assertThat(cues.get(2).confidence()).isLessThan(cues.getFirst().confidence());
    }

    @Test
    void namesDatesLocationsAndNegatedDescriptionsDoNotEstablishContext() {
        var source = mapper.createObjectNode().put("language", "Coptic").put("script", "Bengali").put("region", "Egypt")
                .put("name", "Latin").put("period", "Royal period").put("title", "Not a funerary inscription")
                .put("description", "Royal seal attribution disputed").put("culture", "unknown").put("usage", "possibly legal");
        assertThat(ContextCue.read(source)).isEmpty();
        assertThat(ContextCue.read(null)).isEmpty();
    }
}
