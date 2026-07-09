# Build the FAISS index and launch the Streamlit app.
# Usage:  .\build_and_run.ps1

Write-Host "Installing Python dependencies..."
pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    Write-Error "pip install failed."
    exit 1
}

# Build the FAISS index only if it doesn't exist
$indexDir = Join-Path $PSScriptRoot "vector_store\faiss_index"
if (-Not (Test-Path $indexDir)) {
    Write-Host "FAISS index not found - building now..."
    python -m vector_store.build_index
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Index build failed."
        exit 1
    }
    Write-Host "Index built successfully."
} else {
    Write-Host "FAISS index already exists - skipping build."
}

Write-Host "Launching Streamlit app..."
streamlit run app.py

