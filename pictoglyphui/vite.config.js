import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { observationProxy } from './observationProxy.js';
import { reviewWorkspace } from './reviewWorkspace.js';
import { researchStatus } from './researchStatus.js';

const apiPort = Number(process.env.PICTOGLYPH_OBSERVATION_API_PORT ?? '8080');

const localApi = {
    name: 'local-observation-api',
    configureServer(server) { server.middlewares.use(researchStatus()); server.middlewares.use(reviewWorkspace()); server.middlewares.use(observationProxy(fetch, apiPort)); },
    configurePreviewServer(server) { server.middlewares.use(researchStatus()); server.middlewares.use(reviewWorkspace()); server.middlewares.use(observationProxy(fetch, apiPort)); }
};

export default defineConfig({
    plugins: [react(), localApi],
    server: { host: '127.0.0.1', port: 3000, strictPort: true, cors: false },
    preview: { host: '127.0.0.1', port: 3000, strictPort: true, cors: false }
});
