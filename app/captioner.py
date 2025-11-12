"""Image captioning using Hugging Face BLIP."""
import torch
import cv2
from PIL import Image
import numpy as np
from transformers import BlipProcessor, BlipForConditionalGeneration
from app.config import config

class ImageCaptioner:
    """BLIP-based image captioner."""
    
    def __init__(self):
        """Initialize the captioner."""
        # TODO: Download BLIP model on first run
        self.processor = BlipProcessor.from_pretrained(config.BLIP_MODEL)
        self.model = BlipForConditionalGeneration.from_pretrained(config.BLIP_MODEL)
        
        # Use GPU if available
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
    
    def generate_caption(self, image: np.ndarray) -> str:
        """
        Generate caption for an image.
        
        Args:
            image: Input image as numpy array (BGR format from OpenCV)
            
        Returns:
            Generated caption string
        """
        try:
            # Convert BGR to RGB and create PIL Image
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if len(image.shape) == 3 else image
            pil_image = Image.fromarray(image_rgb)
            
            # Process image
            inputs = self.processor(pil_image, return_tensors="pt").to(self.device)
            
            # Generate caption
            with torch.no_grad():
                out = self.model.generate(**inputs, max_length=50, num_beams=5)
            
            caption = self.processor.decode(out[0], skip_special_tokens=True)
            return caption
            
        except Exception as e:
            print(f"Captioning error: {e}")
            return "Unable to generate caption"
    
    def generate_conditional_caption(self, image: np.ndarray, prompt: str = "a photo of") -> str:
        """
        Generate conditional caption with prompt.
        
        Args:
            image: Input image as numpy array
            prompt: Text prompt for conditional generation
            
        Returns:
            Generated caption string
        """
        try:
            # Convert BGR to RGB and create PIL Image
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if len(image.shape) == 3 else image
            pil_image = Image.fromarray(image_rgb)
            
            # Process image with text prompt
            inputs = self.processor(pil_image, prompt, return_tensors="pt").to(self.device)
            
            # Generate caption
            with torch.no_grad():
                out = self.model.generate(**inputs, max_length=50, num_beams=5)
            
            caption = self.processor.decode(out[0], skip_special_tokens=True)
            return caption
            
        except Exception as e:
            print(f"Conditional captioning error: {e}")
            return "Unable to generate caption"