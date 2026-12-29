package com.pictoglyph.pictoglyphapi.ml.language;

import lombok.RequiredArgsConstructor;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.*;

import java.util.List;

@RestController
@RequestMapping("/symbols/{symbolId}")
@RequiredArgsConstructor
public class LanguagePredictionController {
    private final LanguagePredictionClient client;
    private final PredictionStore store;

    @PostMapping("/predict-language")
    @ResponseStatus(HttpStatus.CREATED)
    public PredictionView predict(@PathVariable long symbolId) {
        String path = store.requireSymbol(symbolId).getImagePath();
        return store.save(symbolId, path, client.predict(symbolId, path));
    }

    @GetMapping("/predictions")
    public List<PredictionView> history(@PathVariable long symbolId) {
        return store.history(symbolId);
    }
}
