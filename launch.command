#!/bin/bash
# SpectraFit-γ — macOS/Linux launcher
# Double-click this file to start the server and open the browser

cd "$(dirname "$0")"

PORT=5002

# Check Python
if command -v python3 &>/dev/null; then
    PY=python3
elif command -v python &>/dev/null; then
    PY=python
else
    echo "Error: Python not found. Please install Python 3."
    read -p "Press Enter to exit..."
    exit 1
fi

# Install dependencies if needed
$PY -c "import flask" 2>/dev/null || $PY -m pip install -r requirements.txt

# Kill any existing SpectraFit process on the port
lsof -ti:$PORT 2>/dev/null | while read pid; do
  ps -p "$pid" -o args= 2>/dev/null | grep -q "app.py" && kill "$pid" 2>/dev/null
done

echo "Starting SpectraFit-γ on http://localhost:$PORT"
echo "Server will auto-shutdown when you close the browser tab."
echo ""

# Open browser after short delay
(sleep 2 && open "http://localhost:$PORT" 2>/dev/null || xdg-open "http://localhost:$PORT" 2>/dev/null) &

# Start server (auto-shutdown enabled)
PORT=$PORT $PY app.py
