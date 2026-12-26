(() => {
    const links = [['/', 'Observations'], ['/review', 'Sign review'], ['/library', 'Data library'], ['/processing', 'Processing'], ['/learning.html', 'Model learning']];
    class PictoGlyphNavigation extends HTMLElement {
        connectedCallback() {
            if (this.querySelector('nav')) return;
            const active = location.pathname.replace(/\/+$/, '') || '/';
            const inner = document.createElement('div');
            inner.className = 'pg-nav-inner';
            const brand = document.createElement('a');
            brand.className = 'pg-nav-brand'; brand.href = '/'; brand.textContent = 'PictoGlyph';
            const nav = document.createElement('nav');
            nav.setAttribute('aria-label', 'Main navigation');
            for (const [href, text] of links) {
                const a = document.createElement('a'); a.href = href; a.textContent = text;
                if (href === active) a.setAttribute('aria-current', 'page');
                nav.append(a);
            }
            inner.append(brand, nav); this.append(inner);
        }
    }
    if (!customElements.get('pg-site-navigation')) customElements.define('pg-site-navigation', PictoGlyphNavigation);
})();
