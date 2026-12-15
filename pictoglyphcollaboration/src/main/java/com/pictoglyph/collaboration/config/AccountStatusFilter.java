package com.pictoglyph.collaboration.config;

import com.pictoglyph.collaboration.identity.AccountDirectory;
import com.pictoglyph.collaboration.identity.CollaborationPrincipal;
import jakarta.servlet.FilterChain;
import jakarta.servlet.ServletException;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import org.springframework.security.core.context.SecurityContextHolder;
import org.springframework.web.filter.OncePerRequestFilter;

import java.io.IOException;

final class AccountStatusFilter extends OncePerRequestFilter {
    private final AccountDirectory accounts;

    AccountStatusFilter(AccountDirectory accounts) {
        this.accounts = accounts;
    }

    @Override
    protected void doFilterInternal(HttpServletRequest request, HttpServletResponse response, FilterChain chain) throws ServletException, IOException {
        var authentication = SecurityContextHolder.getContext().getAuthentication();
        if (authentication != null && authentication.getPrincipal() instanceof CollaborationPrincipal principal) {
            boolean valid = accounts.current(principal.accountId()).filter(current -> current.isEnabled()
                    && current.authVersion() == principal.authVersion()
                    && current.getUsername().equals(principal.getUsername())
                    && current.getAuthorities().equals(principal.getAuthorities())).isPresent();
            if (!valid) {
                SecurityContextHolder.clearContext();
                var session = request.getSession(false);
                if (session != null) session.invalidate();
                response.setStatus(HttpServletResponse.SC_UNAUTHORIZED);
                return;
            }
        }
        chain.doFilter(request, response);
    }
}
