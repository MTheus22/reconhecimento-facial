#!/bin/bash

# Face Recognition System - Setup Script

echo "================================="
echo "Face Recognition System - Setup"
echo "================================="
echo ""

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Create virtual environment if it doesn't exist
if [ ! -d ".venv" ]; then
    echo ""
    echo "Creating virtual environment..."
    python3 -m venv .venv
    echo "✓ Virtual environment created"
fi

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source .venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install -r requirements.txt

echo ""
echo "================================="
echo "✓ Setup complete!"
echo "================================="
echo ""
echo "Next steps:"
echo "1. Activate the virtual environment:"
echo "   source .venv/bin/activate"
echo ""
echo "2. Add event photos to: event_photos/"
echo ""
echo "3. Index the photos:"
echo "   python main.py index"
echo ""
echo "4. Search for a person:"
echo "   python main.py search query_photos/photo.jpg"
echo ""
