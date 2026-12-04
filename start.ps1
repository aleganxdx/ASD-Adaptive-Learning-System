Write-Host "=== ASD Adaptive Learning System Startup ==="
python tools/verify_production_checkpoints.py
if ($LASTEXITCODE -ne 0) {
    Write-Error "Checkpoint verification failed. Aborting startup."
    exit 1
}
Write-Host "Starting Flask server on http://127.0.0.1:5000 ..."
python backend/app.py
