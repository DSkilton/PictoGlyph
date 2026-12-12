package com.pictoglyph.pictoglyphapi.observation;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import static org.junit.jupiter.api.Assertions.*;

class ObservationImageReaderTest {
    @TempDir Path temp;

    @Test
    void verifiesSourceAndProducesExactCrop() throws Exception {
        Path source = temp.resolve("source.png");
        BufferedImage image = new BufferedImage(12, 10, BufferedImage.TYPE_INT_RGB);
        image.setRGB(3, 4, 0x00cc44);
        assertTrue(ImageIO.write(image, "png", source.toFile()));
        String hash = ObservationImageReader.sha256(Files.readAllBytes(source));
        ObservationCrop result = new ObservationImageReader().crop(temp, source, hash, new ObservationGeometry(3, 4, 5, 4));
        BufferedImage crop = ImageIO.read(new ByteArrayInputStream(result.png()));
        assertEquals(5, crop.getWidth());
        assertEquals(4, crop.getHeight());
        assertEquals(image.getRGB(3, 4), crop.getRGB(0, 0));
        assertEquals(hash, result.sourceSha256());
        assertEquals(ObservationImageReader.sha256(result.png()), result.cropSha256());
        byte[] changed = result.png();
        changed[0] = 0;
        assertNotEquals(changed[0], result.png()[0]);
    }

    @Test
    void rejectsInvalidGeometryAndOverflow() {
        assertThrows(IllegalArgumentException.class, () -> new ObservationGeometry(-1, 0, 1, 1));
        assertThrows(IllegalArgumentException.class, () -> new ObservationGeometry(0, 0, Integer.MAX_VALUE, 2));
        assertThrows(IllegalArgumentException.class, () -> new ObservationGeometry(Integer.MAX_VALUE, 0, 2, 2).validateWithin(20, 20));
    }

    @Test
    void rejectsChangedSourceAndOutsideRoot() throws Exception {
        Path source = temp.resolve("source.png");
        ImageIO.write(new BufferedImage(10, 10, BufferedImage.TYPE_INT_RGB), "png", source.toFile());
        String checksum = ObservationImageReader.sha256(Files.readAllBytes(source));
        var geometry = new ObservationGeometry(0, 0, 2, 2);
        var reader = new ObservationImageReader();
        Path other = Files.createDirectory(temp.resolve("other"));
        assertThrows(IllegalArgumentException.class, () -> reader.crop(other, source, checksum, geometry));
        assertThrows(IllegalArgumentException.class, () -> reader.crop(temp, source, "0".repeat(64), geometry));
        assertThrows(IllegalArgumentException.class, () -> reader.crop(temp, source, checksum, new ObservationGeometry(9, 9, 2, 2)));
    }
}
