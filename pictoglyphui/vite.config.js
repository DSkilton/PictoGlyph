import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { observationProxy } from './observationProxy.js';

export default defineConfig({
    plugins: [react(), { name: 'local-observation-api', configureServer(server) { server.middlewares.use(observationProxy(process.env.PICTOGLYPH_RESEARCH_IMPORT_TOKEN)); } }],
    server: { host: '127.0.0.1', port: 3000, strictPort: true, cors: false },
    preview: { host: '127.0.0.1', port: 3000, strictPort: true }
});
