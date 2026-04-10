#!/bin/bash
# White OLED EL Spectrum Fitter — Linux launcher
# Run: chmod +x launch.sh && ./launch.sh

cd "$(dirname "$0")"

PORT=5002

# Check Python
if command -v python3 &>/dev/null; then
    PY=python3
elif command -v python &>/dev/null; then
    PY=python
else
    echo "Error: Python not found. Please install Python 3."
    exit 1
fi

# Install dependencies if needed
$PY -c "import flask" 2>/dev/null || $PY -m pip install -r requirements.txt

echo "Starting White OLED EL Spectrum Fitter on http://localhost:$PORT"
echo "Press Ctrl+C to stop."
echo ""

# Open browser after short delay
(sleep 2 && xdg-open "http://localhost:$PORT" 2>/dev/null) &

# Start server
$PY -c "from app import app; app.config['TEMPLATES_AUTO_RELOAD']=True; app.run(debug=False, port=$PORT)"
