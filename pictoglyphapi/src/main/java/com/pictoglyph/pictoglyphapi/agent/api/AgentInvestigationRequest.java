package com.pictoglyph.pictoglyphapi.agent.api;

import com.pictoglyph.pictoglyphapi.agent.ArchiveKey;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Positive;
import jakarta.validation.constraints.Size;
import java.util.List;

public record AgentInvestigationRequest(@Positive Long symbolId, @Positive Long languageId, @Positive Long placeId,
                                        @Size(max = 1000) String question, @Size(max = 20) List<@NotNull @Valid ArchiveKey> sources) {}
