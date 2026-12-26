package com.pictoglyph.pictoglyphapi.observation;

import jakarta.servlet.http.HttpServletRequest;
import org.springframework.web.context.request.RequestContextHolder;
import org.springframework.web.context.request.ServletRequestAttributes;

final class LocalObservationReadAccess {
    private LocalObservationReadAccess() {}

    static boolean allowed(boolean enabled, String address) {
        if (!(RequestContextHolder.getRequestAttributes() instanceof ServletRequestAttributes attributes)) return false;
        return allowed(enabled, address, attributes.getRequest());
    }

    static boolean allowed(boolean enabled, String address, HttpServletRequest request) {
        if (!enabled || !"127.0.0.1".equals(address) || !"GET".equals(request.getMethod())) return false;
        if (!"127.0.0.1".equals(request.getRemoteAddr()) && !"0:0:0:0:0:0:0:1".equals(request.getRemoteAddr()) && !"::1".equals(request.getRemoteAddr())) return false;
        if (request.getHeader("Forwarded") != null || request.getHeader("X-Forwarded-For") != null) return false;
        String host = request.getHeader("Host");
        if (host == null || !host.matches("(?:localhost|127\\.0\\.0\\.1)(?::[0-9]+)?")) return false;
        String origin = request.getHeader("Origin");
        String site = request.getHeader("Sec-Fetch-Site");
        return (origin == null || origin.equals("http://" + host)) && !"cross-site".equals(site) && !"same-site".equals(site);
    }
}
