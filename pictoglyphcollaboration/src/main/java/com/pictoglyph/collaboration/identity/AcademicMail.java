package com.pictoglyph.collaboration.identity;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.mail.MailException;
import org.springframework.mail.SimpleMailMessage;
import org.springframework.mail.javamail.JavaMailSender;
import org.springframework.stereotype.Service;
import org.springframework.web.server.ResponseStatusException;
import org.springframework.http.HttpStatus;

@Service
public class AcademicMail {
    private static final Logger LOGGER = LoggerFactory.getLogger(AcademicMail.class);
    private final ObjectProvider<JavaMailSender> sender;
    private final boolean enabled;
    private final boolean invitations;
    private final String from;
    private final String host;

    public AcademicMail(ObjectProvider<JavaMailSender> sender, @Value("${collaboration.registration.enabled:false}") boolean enabled,
                        @Value("${collaboration.mail.from:}") String from, @Value("${spring.mail.host:}") String host,
                        @Value("${collaboration.registration.invitations:false}") boolean invitations) {
        this.sender = sender;
        this.enabled = enabled;
        this.from = from;
        this.host = host;
        this.invitations = invitations;
    }

    public String registrationMode() {
        if (invitations) return "invitation";
        return enabled && !from.isBlank() && !host.isBlank() && sender.getIfAvailable() != null ? "email" : "disabled";
    }

    public void requireEnabled() {
        if (!registrationMode().equals("email")) throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE, "Academic registration is not enabled");
    }

    public void deliver(RegistrationService.Delivery delivery) {
        SimpleMailMessage message = new SimpleMailMessage();
        message.setFrom(from);
        message.setTo(delivery.address());
        message.setSubject("PictoGlyph academic account");
        String action = delivery.purpose().equals("VERIFY_EMAIL") ? "verify your email address" : "reset your password";
        message.setText("Use the following code to " + action + " on PictoGlyph:\n\n" + delivery.token() + "\n\nThe code expires after 30 minutes. If you did not request this, ignore this message.");
        try {
            sender.getObject().send(message);
        } catch (MailException error) {
            LOGGER.warn("Academic account email delivery failed; recipient can retry. No account or token logged.");
        }
    }
}
