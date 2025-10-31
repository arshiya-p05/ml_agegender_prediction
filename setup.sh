#!/bin/bash

# Install Python dependencies
pip install -r requirements.txt

# Create necessary directories
mkdir -p checkpoints

# Download the pre-trained model if it doesn't exist
if [ ! -f "checkpoints/best.pt" ]; then
    echo "Downloading pre-trained model..."
    # Add download command here if you have a direct link to the model
    # Example: wget -O checkpoints/best.pt "YOUR_MODEL_DOWNLOAD_LINK"
    echo "Please place your model file at checkpoints/best.pt"
fi

echo "Setup complete! Run 'streamlit run app.py' to start the app."
