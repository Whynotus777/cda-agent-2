# CDA Autonomous RL Studio

Vite + React + TypeScript console for the offline CDA RL optimizer.

```bash
# from the repository root
python -m cda_studio.server

# from apps/studio
npm install
npm run dev
```

The dev server listens on port 5173 and proxies `/api` to `http://127.0.0.1:8787`.

```bash
npm test
npm run build
```

If the API is down, the UI loads `src/data/defaultBenchmark.json`, which is the verified seed-42 surrogate benchmark.
