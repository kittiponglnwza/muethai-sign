import { defineConfig } from 'vite';

export default defineConfig({
  server: {
    port: 5173,
    open: false,
  },
  build: {
    target: 'es2022',
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('onnxruntime-web')) return 'vendor-ort';
          if (id.includes('@mediapipe/tasks-vision')) return 'vendor-mediapipe';
          if (id.includes('@google/genai')) return 'vendor-genai';
          return undefined;
        },
      },
    },
  },
});
