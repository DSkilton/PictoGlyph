package com.pictoglyph.pictoglyphapi.observation;

public record ObservationGeometry(int x, int y, int width, int height) {
    public ObservationGeometry {
        if (x < 0 || y < 0 || width <= 0 || height <= 0 || (long) width * height > 4_000_000L) {
            throw new IllegalArgumentException("Invalid crop geometry or crop exceeds 4 million pixels");
        }
    }

    public void validateWithin(int sourceWidth, int sourceHeight) {
        if (sourceWidth <= 0 || sourceHeight <= 0 || (long) x + width > sourceWidth || (long) y + height > sourceHeight) {
            throw new IllegalArgumentException("Crop lies outside the source raster");
        }
    }
}
