package com.pictoglyph.collaboration.identity;

import org.junit.jupiter.api.Test;

import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

class IdentityPolicyTest {
    @Test void normalizesButDoesNotConfuseInstitutionDomainWithSuffix() {
        assertEquals(new AcademicEmail("researcher@example.ac.uk", "example.ac.uk"), AcademicEmail.parse(" Researcher@Example.AC.UK "));
        assertEquals("example.ac.uk.evil.invalid", AcademicEmail.parse("researcher@example.ac.uk.evil.invalid").domain());
        for (String invalid : Set.of("a@@example.ac.uk","a@example.ac.uk.","a@-example.ac.uk","a@a..uk","a @example.ac.uk",".a@example.ac.uk","a@localhost")) {
            assertThrows(IllegalArgumentException.class, () -> AcademicEmail.parse(invalid));
        }
    }

    @Test void verificationCodesAreRandomAndOnlyDigestsArePersistable() {
        String first = VerificationToken.generate();
        String second = VerificationToken.generate();
        assertEquals(43, first.length());
        assertNotEquals(first, second);
        assertEquals(64, VerificationToken.digest(first).length());
        assertEquals(VerificationToken.digest(first), VerificationToken.digest(first));
        assertNotEquals(VerificationToken.digest(first), VerificationToken.digest(second));
        assertThrows(IllegalArgumentException.class, () -> VerificationToken.digest("invalid"));
    }

    @Test void passwordPolicyAvoidsBcryptTruncation() {
        assertDoesNotThrow(() -> PasswordPolicy.validate("a long passphrase"));
        assertThrows(IllegalArgumentException.class, () -> PasswordPolicy.validate("short"));
        assertThrows(IllegalArgumentException.class, () -> PasswordPolicy.validate("é".repeat(37)));
        assertDoesNotThrow(() -> PasswordPolicy.validate("é".repeat(36)));
    }
}
