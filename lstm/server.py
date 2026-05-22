import base64
import time
import json
import cv2 # Ensure you have opencv-python installed
from flask import Flask
from flask_sock import Sock

app = Flask(__name__)
sock = Sock(app)

# This simulates your AI model's detection status
crime_detected = False

@sock.route('/stream')
def stream(ws):
    global crime_detected
    
    # Open default camera (or replace with your IP camera URL / video path)
    cap = cv2.VideoCapture(0)
    
    # To simulate an alert after a few seconds
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # --- YOUR AI MODEL CODE GOES HERE ---
            # Replace 'current_model_output' with the actual category string your model outputs
            # Examples: "Assault", "Explosion", "Theft", "Normal"
            current_model_output = "Explosion" # <--- YOUR MODEL GOES HERE
            
            # If the output is anything other than "Normal", trigger the red alert UI
            if current_model_output != "Normal":
                crime_detected = True
                crime_type = current_model_output
            else:
                crime_detected = False
                crime_type = "Normal"
            
            # Encode frame to JPEG
            _, buffer = cv2.imencode('.jpg', frame)
            frame_base64 = base64.b64encode(buffer).decode('utf-8')
            
            # Create JSON payload with both video frame and the dynamic alert status
            payload = {
                "alert": crime_detected,
                "type": crime_type,
                "image": frame_base64
            }
            
            # Send payload to Flutter app via WebSocket
            ws.send(json.dumps(payload))
            
            # Control frame rate (~30 fps)
            time.sleep(0.03)
            
    except Exception as e:
        print(f"Connection closed: {e}")
    finally:
        cap.release()

if __name__ == '__main__':
    # Make sure to install flask-sock: pip install flask flask-sock opencv-python
    # Run server on all interfaces so phone can connect
    app.run(host='0.0.0.0', port=5000)
