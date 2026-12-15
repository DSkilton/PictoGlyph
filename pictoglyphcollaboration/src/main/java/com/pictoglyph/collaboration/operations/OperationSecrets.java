package com.pictoglyph.collaboration.operations;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.SQLException;

public final class OperationSecrets {
    private OperationSecrets() {}

    public static String required(String key) {
        String value=System.getenv(key);
        if ((value==null || value.isBlank()) && System.getenv(key+"_FILE")!=null) {
            try { value=Files.readString(Path.of(System.getenv(key+"_FILE"))).strip(); }
            catch(IOException error) { throw new IllegalArgumentException("Cannot read configured secret for "+key); }
        }
        if (value==null || value.isBlank()) throw new IllegalArgumentException("Missing configuration "+key);
        return value;
    }

    public static void requireDatabase(Connection connection) throws SQLException {
        try(var statement=connection.createStatement();var result=statement.executeQuery("SELECT current_database()")) {
            if (!result.next() || !"pictoglyph_collaboration".equals(result.getString(1))) throw new IllegalArgumentException("Refusing database other than pictoglyph_collaboration");
        }
    }
}
