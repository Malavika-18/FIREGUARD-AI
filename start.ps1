# Single-command local startup for FIREGUARD AI
Write-Host "Starting FIREGUARD AI Backend (FastAPI) and Frontend (Vite)..." -ForegroundColor Cyan

Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd backend; python -m uvicorn app.main:app --reload --port 8000"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd frontend; npm run dev"
