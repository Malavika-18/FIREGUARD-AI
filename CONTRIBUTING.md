# Contributing to FIREGUARD AI

1. Fork the repository and create a feature branch from `main`.
2. Keep all simulation, geospatial, and ML logic in `backend/app/core/`.
3. Never commit `.env` files, API keys, or private uploaded datasets.
4. Run `python -m pytest tests/ -q` in `backend/` and `npm run build` in `frontend/` before opening a pull request.
