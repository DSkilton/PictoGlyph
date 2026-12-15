package com.pictoglyph.collaboration.identity;

import java.util.Locale;
import java.util.regex.Pattern;

public record AcademicEmail(String address, String domain) {
    private static final Pattern LOCAL = Pattern.compile("[a-z0-9_+.-]{1,64}");
    private static final Pattern LABEL = Pattern.compile("[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?");

    public static AcademicEmail parse(String input) {
        if (input == null || input.length() > 254) throw new IllegalArgumentException("Invalid email");
        String email = input.strip().toLowerCase(Locale.ROOT);
        int separator = email.indexOf('@');
        if (separator < 1 || separator != email.lastIndexOf('@')) throw new IllegalArgumentException("Invalid email");
        String local = email.substring(0, separator);
        String domain = email.substring(separator + 1);
        if (!LOCAL.matcher(local).matches() || local.startsWith(".") || local.endsWith(".") || local.contains("..") || !validDomain(domain)) throw new IllegalArgumentException("Invalid email");
        return new AcademicEmail(email, domain);
    }

    public static boolean validDomain(String domain) {
        if (domain == null || domain.length() > 253 || !domain.contains(".")) return false;
        for (String label : domain.split("\\.", -1)) if (!LABEL.matcher(label).matches()) return false;
        return true;
    }
}
