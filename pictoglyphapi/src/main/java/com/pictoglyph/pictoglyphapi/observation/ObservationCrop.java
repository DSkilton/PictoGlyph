package com.pictoglyph.pictoglyphapi.observation;

public record ObservationCrop(String sourceSha256, int sourceWidth, int sourceHeight, String cropSha256, byte[] png) {
    public ObservationCrop {
        png = png.clone();
    }

    @Override
    public byte[] png() {
        return png.clone();
    }
}
