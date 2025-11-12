"""Minimal backend for testing without ML dependencies."""
from fastapi import FastAPI
from datetime import datetime
import uvicorn

app = FastAPI(title="Suspect Detection AI - Simple Backend")

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now(),
        "version": "1.0.0"
    }

@app.post("/api/stream-frame")
async def analyze_frame(request: dict):
    # Mock response for testing
    return {
        "flagged": False,
        "confidence_score": 0.0,
        "caption": "Mock analysis - ML models not loaded",
        "matched_keywords": [],
        "detections": [],
        "event_id": None
    }

@app.get("/api/flagged")
async def get_flagged_events():
    return []

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)