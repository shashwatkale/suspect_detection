"""Configuration management for Suspect Detection AI."""
import os
from typing import List

class Config:
    """Application configuration."""
    
    # Database
    DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./data/suspect_detection.db")
    
    # Detection settings
    DETECTOR_CONF_THRESHOLD = float(os.getenv("DETECTOR_CONF_THRESHOLD", "0.3"))
    FRAME_RATE = int(os.getenv("FRAME_RATE", "5"))
    CONSECUTIVE_FRAMES_REQUIRED = int(os.getenv("CONSECUTIVE_FRAMES_REQUIRED", "3"))
    
    # Matcher keywords
    MATCHER_KEYWORDS = os.getenv(
        "MATCHER_KEYWORDS", 
        "weapon,gun,knife,sword,rifle,pistol,handgun,blade,firearm,revolver,shotgun,assault,machete,dagger,axe,bomb,explosive,grenade,ammunition,bullet,violence,attack,threat,robbery,burglary,theft,murder,killing,blood,fight,assault,criminal,suspect,danger,emergency,police,arrest,crime,illegal,drugs,narcotics,cocaine,heroin,marijuana,cannabis,syringe,needle,mask,balaclava,crowbar,lockpick,breaking,vandalism,arson,fire,smoke,destruction,potential_weapon,potential_long_weapon,baseball bat,person_detected,armed,holding,pointing,aiming,shooting,brandishing,threatening"
    ).split(",")
    
    # Storage
    FLAGS_DIR = os.getenv("FLAGS_DIR", "./data/flags")
    RETENTION_DAYS = int(os.getenv("RETENTION_DAYS", "30"))
    
    # Model settings
    YOLO_MODEL = os.getenv("YOLO_MODEL", "yolov8n.pt")  # Lightweight for demo
    BLIP_MODEL = os.getenv("BLIP_MODEL", "Salesforce/blip-image-captioning-base")
    
    # API settings
    API_HOST = os.getenv("API_HOST", "0.0.0.0")
    API_PORT = int(os.getenv("API_PORT", "8000"))
    
    @classmethod
    def get_matcher_keywords(cls) -> List[str]:
        """Get normalized matcher keywords."""
        return [kw.strip().lower() for kw in cls.MATCHER_KEYWORDS if kw.strip()]

config = Config()