package com.pictoglyph.pictoglyphapi.agent;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Pattern;
import jakarta.validation.constraints.Size;

public record ArchiveKey(@NotBlank @Pattern(regexp = "cdli|cdli-live|ochre|oracc") String sourceId,
                         @NotBlank @Size(max = 255) String recordKey) {}
