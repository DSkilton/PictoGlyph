package com.pictoglyph.pictoglyphapi.observation;

import javax.imageio.ImageIO;
import javax.imageio.ImageReader;
import javax.imageio.stream.MemoryCacheImageInputStream;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.Locale;

public final class ObservationImageReader {
    private static final int MAX_SOURCE_BYTES = 64 * 1024 * 1024;
    private static final long MAX_SOURCE_PIXELS = 25_000_000L;

    public ObservationCrop crop(Path trustedRoot, Path source, String expectedSha256, ObservationGeometry geometry) throws IOException {
        if (expectedSha256 == null || !expectedSha256.matches("(?i)[0-9a-f]{64}") || !source.isAbsolute()) {
            throw new IllegalArgumentException("A local absolute image path and SHA-256 are required");
        }
        Path root = trustedRoot.toRealPath();
        Path actual = source.toRealPath();
        if (!actual.startsWith(root) || !Files.isRegularFile(actual)) {
            throw new IllegalArgumentException("Image is outside the configured research root or is not a regular file");
        }
        byte[] bytes;
        try (InputStream in = Files.newInputStream(actual)) {
            bytes = in.readNBytes(MAX_SOURCE_BYTES + 1);
        }
        if (bytes.length > MAX_SOURCE_BYTES || !sha256(bytes).equalsIgnoreCase(expectedSha256)) {
            throw new IllegalArgumentException("Source image is too large or its checksum has changed");
        }
        try (var input = new MemoryCacheImageInputStream(new ByteArrayInputStream(bytes))) {
            var readers = ImageIO.getImageReaders(input);
            if (!readers.hasNext()) {
                throw new IllegalArgumentException("Unsupported source image format");
            }
            ImageReader reader = readers.next();
            try {
                String format = reader.getFormatName().toLowerCase(Locale.ROOT);
                if (!format.equals("jpeg") && !format.equals("png")) {
                    throw new IllegalArgumentException("Only JPEG and PNG source rasters are supported");
                }
                reader.setInput(input, true, true);
                int w = reader.getWidth(0);
                int h = reader.getHeight(0);
                if ((long) w * h > MAX_SOURCE_PIXELS) {
                    throw new IllegalArgumentException("Source raster exceeds 25 million pixels");
                }
                geometry.validateWithin(w, h);
                BufferedImage image = reader.read(0);
                BufferedImage crop = image.getSubimage(geometry.x(), geometry.y(), geometry.width(), geometry.height());
                var output = new ByteArrayOutputStream();
                if (!ImageIO.write(crop, "png", output)) {
                    throw new IOException("PNG encoder unavailable");
                }
                byte[] png = output.toByteArray();
                if (png.length > 20_000_000) {
                    throw new IllegalArgumentException("Encoded crop exceeds 20 MB");
                }
                return new ObservationCrop(sha256(bytes), w, h, sha256(png), png);
            } finally {
                reader.dispose();
            }
        }
    }

    public static String sha256(byte[] bytes) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
        } catch (NoSuchAlgorithmException error) {
            throw new IllegalStateException(error);
        }
    }
}
