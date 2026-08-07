#!/usr/bin/env bash
# Launches the premium liquid glassmorphism localhost web frontend.
# Run from the project root: bash scripts/run_frontend.sh

set -e

# Use system python or virtual environment python
if [ -d ".venv" ]; then
    echo "Starting frontend with virtual environment Python..."
    PYTHON_EXE=".venv/bin/python3"
elif [ -d "venv" ]; then
    echo "Starting frontend with venv Python..."
    PYTHON_EXE="venv/bin/python3"
else
    echo "Starting frontend with system Python..."
    PYTHON_EXE="python3"
fi

# Ensure Flask and PyYAML are installed (or run under correct environment)
$PYTHON_EXE -c "import flask; import yaml" 2>/dev/null || {
    echo "Error: Required packages 'flask' or 'pyyaml' are not installed in the active environment."
    echo "Please run: pip install flask pyyaml"
    exit 1
}

echo "Launching Signify Localhost Web Interface at http://localhost:5000"
echo "Press Ctrl+C to terminate the server."
echo ""

$PYTHON_EXE src/frontend/app.py
