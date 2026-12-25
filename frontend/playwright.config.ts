import { defineConfig } from '@playwright/test'

// Needs a build made with VITE_API_URL=http://localhost:8000 (npm run build).
const python = process.env.PYTHON ?? '.venv/bin/python'
export default defineConfig({
  testDir: 'e2e', timeout: 120_000, fullyParallel: true, workers: 2, retries: 0,
  reporter: [['list']],
  use: { baseURL: 'http://localhost:4173', viewport: { width: 1360, height: 900 }, trace: 'retain-on-failure', actionTimeout: 15_000 },
  webServer: [
    { command: 'npx vite preview --port 4173 --strictPort', port: 4173, reuseExistingServer: true },
    {
      command: `${python} -m uvicorn backend.app.main:app --port 8000`, cwd: '..', url: 'http://localhost:8000/ready', reuseExistingServer: true,
      env: { SENTINEL_DATABASE_URL: 'sqlite:///:memory:', SENTINEL_CORS_ORIGINS: 'http://localhost:4173', OMP_NUM_THREADS: '1' },
    },
  ],
})
