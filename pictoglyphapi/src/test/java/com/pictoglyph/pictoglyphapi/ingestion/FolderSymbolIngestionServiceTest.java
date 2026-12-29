package com.pictoglyph.pictoglyphapi.ingestion;

import ch.qos.logback.classic.Logger;
import ch.qos.logback.classic.spi.ILoggingEvent;
import ch.qos.logback.core.read.ListAppender;
import com.pictoglyph.pictoglyphapi.entities.core.Language;
import com.pictoglyph.pictoglyphapi.entities.core.Symbol;
import com.pictoglyph.pictoglyphapi.entities.enums.IngestionStatus;
import com.pictoglyph.pictoglyphapi.entities.ingestion.IngestionJob;
import com.pictoglyph.pictoglyphapi.ingestion.api.ManualProcessingFileResponse;
import com.pictoglyph.pictoglyphapi.repositories.core.LanguageRepository;
import com.pictoglyph.pictoglyphapi.repositories.core.SymbolRepository;
import com.pictoglyph.pictoglyphapi.repositories.ingestion.IngestionJobRepository;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.junit.jupiter.api.io.TempDir;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Optional;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;

@ExtendWith(MockitoExtension.class)
class FolderSymbolIngestionServiceTest {
    @TempDir Path folder;
    @Mock LanguageRepository languages;
    @Mock SymbolRepository symbols;
    @Mock IngestionJobRepository jobs;

    private final Logger logger = (Logger) LoggerFactory.getLogger(FolderSymbolIngestionService.class);
    private final ListAppender<ILoggingEvent> events = new ListAppender<>();
    private final Language language = Language.builder().id(3L).build();
    private FolderSymbolIngestionService service;
    private IngestionJob job;

    @BeforeEach
    void setUp() {
        events.start();
        logger.addAppender(events);
        service = new FolderSymbolIngestionService(languages, symbols, jobs);
        when(jobs.save(any(IngestionJob.class))).thenAnswer(call -> {
            job = call.getArgument(0);
            job.setId(7L);
            return job;
        });
    }

    @AfterEach
    void detachLog() {
        logger.detachAppender(events);
        events.stop();
    }

    @Test
    void continuesPastLookupAndSaveFailuresAndDoesNotOverwriteReviewFiles() throws IOException {
        var review = Files.createDirectory(folder.resolve("_manual_processing"));
        Files.writeString(review.resolve("notes.txt"), "previous");
        Files.writeString(folder.resolve("notes.txt"), "current");
        Files.writeString(folder.resolve("a.png"), "lookup fails");
        Files.writeString(folder.resolve("b.jpg"), "save fails");
        Files.writeString(folder.resolve("c.svg"), "already saved");
        var good = Files.writeString(folder.resolve("last sign.PNG"), "valid");
        when(languages.findById(3L)).thenReturn(Optional.of(language));
        when(symbols.existsByLanguageIdAndSymbolCodeIgnoreCase(3L, "A")).thenThrow(new IllegalStateException("lookup failed"));
        when(symbols.existsByLanguageIdAndSymbolCodeIgnoreCase(3L, "B")).thenReturn(false);
        when(symbols.existsByLanguageIdAndSymbolCodeIgnoreCase(3L, "C")).thenReturn(true);
        when(symbols.existsByLanguageIdAndSymbolCodeIgnoreCase(3L, "LAST_SIGN")).thenReturn(false);
        when(symbols.save(any(Symbol.class))).thenAnswer(call -> {
            Symbol symbol = call.getArgument(0);
            if ("B".equals(symbol.getSymbolCode())) throw new IllegalStateException("save failed");
            assertThat(symbol.getLanguage()).isSameAs(language);
            assertThat(symbol.getSymbolCode()).isEqualTo("LAST_SIGN");
            assertThat(symbol.getImagePath()).isEqualTo(good.toString());
            symbol.setId(42L);
            return symbol;
        });

        var result = service.ingestFolder(3L, folder.toString());

        assertThat(result.createdSymbolIds()).containsExactly(42L);
        assertThat(result.skippedCount()).isEqualTo(1);
        assertThat(result.manualProcessingFiles()).hasSize(3);
        assertThat(result.manualProcessingFiles()).extracting(ManualProcessingFileResponse::reason)
                .anyMatch(reason -> reason.contains("Unsupported file type"))
                .anyMatch(reason -> reason.contains("Could not save symbol"));
        assertThat(job.getStatus()).isEqualTo(IngestionStatus.COMPLETED_WITH_MANUAL_PROCESSING);
        assertThat(job.getImportedCount()).isEqualTo(1);
        assertThat(job.getSkippedCount()).isEqualTo(1);
        assertThat(job.getManualProcessingCount()).isEqualTo(3);
        assertThat(Files.readString(review.resolve("notes.txt"))).isEqualTo("previous");
        assertThat(Files.readString(review.resolve("notes_1.txt"))).isEqualTo("current");
        assertThat(folder.resolve("a.png")).exists();
        assertThat(review.resolve("b.jpg")).exists();
        assertThat(good).exists();
        assertThat(events.list).extracting(ILoggingEvent::getFormattedMessage)
                .anyMatch(message -> message.contains("a.png") && message.contains("duplicate"))
                .anyMatch(message -> message.contains("b.jpg") && message.contains("Could not save symbol"))
                .anyMatch(message -> message.contains("notes.txt") && message.contains("Unsupported file type"));
    }

    @Test
    void unavailableReviewDirectoryKeepsFileInPlaceWithoutBlockingValidImports() throws IOException {
        Files.writeString(folder.resolve("_manual_processing"), "not a directory");
        Path failed = Files.writeString(folder.resolve("bad.txt"), "keep me");
        Files.writeString(folder.resolve("good.png"), "valid");
        when(languages.findById(3L)).thenReturn(Optional.of(language));
        when(symbols.save(any(Symbol.class))).thenReturn(Symbol.builder().id(42L).build());

        var result = service.ingestFolder(3L, folder.toString());

        assertThat(result.createdSymbolIds()).containsExactly(42L);
        assertThat(result.manualProcessingFiles()).singleElement().satisfies(file -> {
            assertThat(file.reason()).contains("Unsupported file type", "Could not move file");
            assertThat(file.manualProcessingPath()).isEqualTo(failed.toString());
        });
        assertThat(Files.readString(failed)).isEqualTo("keep me");
    }

    @Test
    void missingLanguageFailsJobBeforeTouchingFiles() throws IOException {
        Path original = Files.writeString(folder.resolve("notes.txt"), "keep me");
        when(languages.findById(3L)).thenReturn(Optional.empty());

        assertInvalidJob(folder, "No language found for id: 3");
        assertThat(original).exists();
        assertThat(folder.resolve("_manual_processing")).doesNotExist();
    }

    @Test
    void missingFolderFailsJobWithoutCreatingTheFolder() {
        when(languages.findById(3L)).thenReturn(Optional.of(language));
        var missing = folder.resolve("missing");
        assertInvalidJob(missing, "Folder does not exist");
        assertThat(missing).doesNotExist();
    }

    @Test
    void regularFileCannotBeUsedAsTheSourceFolder() throws IOException {
        when(languages.findById(3L)).thenReturn(Optional.of(language));
        assertInvalidJob(Files.createFile(folder.resolve("file")), "Path is not a folder");
    }

    private void assertInvalidJob(Path source, String reason) {
        assertThatThrownBy(() -> service.ingestFolder(3L, source.toString()))
                .isInstanceOf(IllegalArgumentException.class).hasMessageContaining(reason);
        assertThat(job.getStatus()).isEqualTo(IngestionStatus.FAILED);
        assertThat(job.getErrorMessage()).contains(reason);
        assertThat(job.getCompletedAt()).isNotNull();
        assertThat(events.list).extracting(ILoggingEvent::getFormattedMessage).anyMatch(message -> message.contains(reason));
        verifyNoInteractions(symbols);
    }
}
