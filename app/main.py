"""FastAPI backend for Suspect Detection AI."""
import json
import os
from datetime import datetime
from typing import List

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from app.config import config
from app.models import Base, FlaggedEvent
from app.schemas import (
    FrameAnalysisRequest, 
    FrameAnalysisResponse, 
    FlaggedEventResponse,
    HealthResponse
)
from app.pipeline import DetectionPipeline

# Database setup
engine = create_engine(config.DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base.metadata.create_all(bind=engine)

# FastAPI app
app = FastAPI(
    title="Suspect Detection AI",
    description="Real-time suspect detection system",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize pipeline
pipeline = DetectionPipeline()

def get_db():
    """Database dependency."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now()
    )

@app.post("/api/stream-frame", response_model=FrameAnalysisResponse)
async def analyze_frame(
    request: FrameAnalysisRequest,
    db: Session = Depends(get_db)
):
    """
    Analyze a single frame for suspicious content.
    
    Args:
        request: Frame analysis request
        db: Database session
        
    Returns:
        Analysis results
    """
    try:
        # Analyze frame
        result = pipeline.analyze_frame(
            request.frame_data, 
            request.timestamp or datetime.now()
        )
        
        # If flagged, save to database
        if result.flagged:
            # Decode image for thumbnail
            image = pipeline.decode_frame(request.frame_data)
            
            # Create database record
            flagged_event = FlaggedEvent(
                timestamp=request.timestamp or datetime.now(),
                confidence_score=result.confidence_score,
                caption=result.caption,
                matched_keywords=json.dumps(result.matched_keywords),
                acknowledged=False
            )
            
            db.add(flagged_event)
            db.commit()
            db.refresh(flagged_event)
            
            # Save thumbnail
            thumbnail_path = pipeline.save_thumbnail(image, flagged_event.id)
            if thumbnail_path:
                flagged_event.thumbnail_path = thumbnail_path
                db.commit()
            
            result.event_id = flagged_event.id
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.get("/api/flagged", response_model=List[FlaggedEventResponse])
async def get_flagged_events(
    limit: int = 50,
    acknowledged: bool = None,
    db: Session = Depends(get_db)
):
    """
    Get flagged events.
    
    Args:
        limit: Maximum number of events to return
        acknowledged: Filter by acknowledgment status
        db: Database session
        
    Returns:
        List of flagged events
    """
    try:
        query = db.query(FlaggedEvent)
        
        if acknowledged is not None:
            query = query.filter(FlaggedEvent.acknowledged == acknowledged)
        
        events = query.order_by(FlaggedEvent.timestamp.desc()).limit(limit).all()
        
        # Convert to response format
        response_events = []
        for event in events:
            response_events.append(FlaggedEventResponse(
                id=event.id,
                timestamp=event.timestamp,
                confidence_score=event.confidence_score,
                caption=event.caption,
                matched_keywords=json.loads(event.matched_keywords),
                thumbnail_path=event.thumbnail_path,
                acknowledged=event.acknowledged
            ))
        
        return response_events
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch events: {str(e)}")

@app.post("/api/acknowledge/{event_id}")
async def acknowledge_event(
    event_id: int,
    db: Session = Depends(get_db)
):
    """
    Acknowledge a flagged event.
    
    Args:
        event_id: Event ID to acknowledge
        db: Database session
    """
    try:
        event = db.query(FlaggedEvent).filter(FlaggedEvent.id == event_id).first()
        if not event:
            raise HTTPException(status_code=404, detail="Event not found")
        
        event.acknowledged = True
        db.commit()
        
        return {"message": "Event acknowledged successfully"}
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to acknowledge event: {str(e)}")

@app.post("/api/demo-upload")
async def demo_upload(
    request: FrameAnalysisRequest,
    db: Session = Depends(get_db)
):
    """
    Demo endpoint for uploading test frames.
    
    Args:
        request: Frame analysis request
        db: Database session
        
    Returns:
        Analysis results
    """
    # Same as analyze_frame but with demo flag
    return await analyze_frame(request, db)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT)