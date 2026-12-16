import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { observationProxy } from './observationProxy.js';
import { academicProxy } from './workspaceProxy.js';
import { signReviewPreviewPlugin } from './signReviewPreview.js';

export default defineConfig(({command, mode}) => ({
    plugins: [react(), ...(command === 'serve' && mode === 'academic-preview' ? [signReviewPreviewPlugin()] : []), { name: 'local-observation-api', configureServer(server) { server.middlewares.use(observationProxy(process.env.PICTOGLYPH_RESEARCH_IMPORT_TOKEN)); } }],
    server: { host: '127.0.0.1', port: 3000, strictPort: true, cors: false, proxy: academicProxy },
    preview: { host: '127.0.0.1', port: 3000, strictPort: true }
}));
