#!/usr/bin/env python3
"""Quick start script for local development."""
import subprocess
import sys
import time
import os
from pathlib import Path

def check_requirements():
    """Check if requirements are installed."""
    try:
        import fastapi
        import streamlit
        import cv2
        import ultralytics
        import transformers
        print("✅ All requirements are installed")
        return True
    except ImportError as e:
        print(f"❌ Missing requirement: {e}")
        print("Run: pip install -r requirements.txt")
        return False

def setup_environment():
    """Setup environment and directories."""
    # Create directories
    os.makedirs("data/flags", exist_ok=True)
    
    # Copy .env if it doesn't exist
    if not os.path.exists(".env"):
        if os.path.exists(".env.example"):
            import shutil
            shutil.copy(".env.example", ".env")
            print("✅ Created .env from .env.example")
        else:
            print("⚠️  No .env.example found, using defaults")
    
    print("✅ Environment setup complete")

def start_backend():
    """Start the FastAPI backend."""
    print("🚀 Starting FastAPI backend...")
    return subprocess.Popen([
        sys.executable, "-m", "app.main"
    ], cwd=".")

def start_frontend():
    """Start the Streamlit frontend."""
    print("🚀 Starting Streamlit frontend...")
    return subprocess.Popen([
        sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
        "--server.port=8501"
    ], cwd=".")

def main():
    """Main function."""
    print("🔍 Suspect Detection AI - Local Development Setup")
    print("=" * 50)
    
    # Check requirements
    if not check_requirements():
        sys.exit(1)
    
    # Setup environment
    setup_environment()
    
    # Start services
    backend_process = start_backend()
    time.sleep(3)  # Give backend time to start
    
    frontend_process = start_frontend()
    
    print("\n" + "=" * 50)
    print("🎉 Services started successfully!")
    print("📱 Frontend: http://localhost:8501")
    print("🔧 Backend API: http://localhost:8000")
    print("📚 API Docs: http://localhost:8000/docs")
    print("\n💡 Press Ctrl+C to stop all services")
    print("=" * 50)
    
    try:
        # Wait for processes
        backend_process.wait()
        frontend_process.wait()
    except KeyboardInterrupt:
        print("\n🛑 Stopping services...")
        backend_process.terminate()
        frontend_process.terminate()
        print("✅ Services stopped")

if __name__ == "__main__":
    main()