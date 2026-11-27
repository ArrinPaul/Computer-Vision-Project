"""
AI Drawing Analyzer - Uses Google Gemini Vision to identify drawings
"""

import cv2
import numpy as np
from voice import gemini_client
import os
from PIL import Image
import io

class AIDrawingAnalyzer:
    """Analyzes drawings using Google Gemini Vision AI"""
    
    def __init__(self):
        """Initialize the AI analyzer"""
        self.model = None
        self.available = gemini_client.is_available()
        if self.available:
            print(f"AI Drawing Analyzer initialized with {gemini_client.get_model_name()}")
        else:
            print("AI Drawing Analyzer: Gemini unavailable (no API key or google-genai missing)")

    def analyze_drawing(self, image):
        """
        Analyze a drawing and return what it represents
        
        Args:
            image: OpenCV image (BGR format) or PIL Image
            
        Returns:
            str: Description of what the AI sees in the drawing
        """
        if not self.available:
            return "AI analysis not available (no API key)"
        
        try:
            # Convert OpenCV image to PIL if needed
            if isinstance(image, np.ndarray):
                # Convert BGR to RGB
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(image_rgb)
            else:
                pil_image = image
            
            # Create prompt for drawing analysis
            prompt = """
            Look at this drawing/sketch and identify what it represents.
            
            Please provide:
            1. What object or concept is drawn (be specific)
            2. A brief description of the drawing style
            3. Your confidence level (High/Medium/Low)
            
            Keep your response concise and friendly.
            Format: "I see a [object]. [description]. Confidence: [level]"
            """
            
            # Generate response
            text = gemini_client.generate_text([prompt, pil_image])
            
            if text:
                return text
            else:
                return "Could not analyze the drawing"
                
        except Exception as e:
            return f"Analysis error: {str(e)}"
    
    def quick_identify(self, image):
        """
        Quick identification - just return the object name
        
        Args:
            image: OpenCV image (BGR format) or PIL Image
            
        Returns:
            str: Quick identification result
        """
        if not self.available:
            return "AI not available"
        
        try:
            # Convert OpenCV image to PIL if needed
            if isinstance(image, np.ndarray):
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(image_rgb)
            else:
                pil_image = image
            
            # Simple prompt for quick identification
            prompt = "In 5 words or less, what is this drawing of?"
            
            text = gemini_client.generate_text([prompt, pil_image])
            
            if text:
                return text
            else:
                return "Unknown"
                
        except Exception as e:
            return f"Error: {str(e)}"
    
    def get_drawing_suggestions(self, partial_drawing):
        """
        Get suggestions for completing a partial drawing
        
        Args:
            partial_drawing: OpenCV image of partial drawing
            
        Returns:
            list: Suggestions for what the user might be drawing
        """
        if not self.available:
            return ["AI not available"]
        
        try:
            # Convert to PIL
            if isinstance(partial_drawing, np.ndarray):
                image_rgb = cv2.cvtColor(partial_drawing, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(image_rgb)
            else:
                pil_image = partial_drawing
            
            prompt = """
            This appears to be an incomplete drawing. Based on what you see so far,
            what are 3 possible things the user might be trying to draw?
            
            Format your response as a simple list:
            1. [suggestion 1]
            2. [suggestion 2]
            3. [suggestion 3]
            """
            
            text = gemini_client.generate_text([prompt, pil_image])
            
            if text:
                # Parse the response into a list
                suggestions = []
                for line in text.split('\n'):
                    line = line.strip()
                    if line and (line[0].isdigit() or line.startswith('-')):
                        # Remove numbering and extract suggestion
                        suggestion = line.split('.', 1)[-1].strip()
                        if suggestion:
                            suggestions.append(suggestion)
                return suggestions[:3] if suggestions else ["Try drawing more!"]
            else:
                return ["Keep drawing..."]
                
        except Exception as e:
            return [f"Error: {str(e)}"]


def test_analyzer():
    """Test the AI Drawing Analyzer"""
    analyzer = AIDrawingAnalyzer()
    
    if not analyzer.available:
        print("Cannot test - AI analyzer not available")
        return
    
    # Create a simple test drawing (a circle)
    test_image = np.zeros((400, 400, 3), dtype=np.uint8)
    test_image[:] = (255, 255, 255)  # White background
    cv2.circle(test_image, (200, 200), 100, (0, 0, 0), 5)  # Black circle
    
    print("\nTesting with a simple circle drawing...")
    result = analyzer.analyze_drawing(test_image)
    print(f"Analysis: {result}")
    
    quick = analyzer.quick_identify(test_image)
    print(f"Quick ID: {quick}")


if __name__ == "__main__":
    test_analyzer()
