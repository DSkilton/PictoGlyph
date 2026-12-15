import {defineConfig} from 'vite';
import react from '@vitejs/plugin-react';
import {fileURLToPath} from 'node:url';

export default defineConfig({
    root: fileURLToPath(new URL('./collaboration/', import.meta.url)),
    plugins: [react()],
    build: {outDir: fileURLToPath(new URL('./dist-collaboration/', import.meta.url)), emptyOutDir: true},
    server: {host: '127.0.0.1', port: 3010, strictPort: true, cors: false, proxy: {'/api': {target: 'http://127.0.0.1:8089', changeOrigin: false}}},
    preview: {host: '127.0.0.1', port: 3010, strictPort: true}
});
