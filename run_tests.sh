#!/bin/bash
# Simple script to run neural network tests from the repository root

# Resolve the project root from this launcher's location. Do not follow
# symlinks: this file is the repository-root entry point.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"
cd "$PROJECT_ROOT"

# Ensure the visualizations directory exists
mkdir -p visualizations tests/results

# Clear problematic environment variables
unset PYTHONHOME
unset PYTHONPATH

# Add the project root to Python path
export PYTHONPATH="$PROJECT_ROOT"

# Run the tests with the system Python
python3 "$PROJECT_ROOT/tests/run_neural_tests.py" "$@"

# Show the visualization locations if requested
if [[ "$*" == *"--visualize"* ]]; then
    echo ""
    echo "=============================================================================="
    echo "VISUALIZATIONS"
    echo "Neural network visualizations are available at:"
    echo "$PROJECT_ROOT/visualizations"
    
    if [ -f "visualizations/visualization_report.html" ]; then
        echo ""
        echo "Visualization HTML report:"
        echo "$PROJECT_ROOT/visualizations/visualization_report.html"
    fi
    echo "=============================================================================="
fi
