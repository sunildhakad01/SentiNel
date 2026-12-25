# Deployment files

| Target | File |
| --- | --- |
| GitHub Pages | [`.github/workflows/deploy-frontend.yml`](../.github/workflows/deploy-frontend.yml) |
| Render (API) | [`render.yaml`](../render.yaml), [`backend/Dockerfile`](../backend/Dockerfile), [`.github/workflows/deploy-backend.yml`](../.github/workflows/deploy-backend.yml) |
| Database | [`migrations/`](../migrations), applied when the container starts |
| Local containers | [`docker-compose.yml`](../docker-compose.yml) |

These files stay where each tool expects them. Hugging Face Spaces is not a target, because Docker Spaces need a paid plan. Steps: [deployment guide](../docs/deployment_guide.md).
