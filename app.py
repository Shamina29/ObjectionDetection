import streamlit as st # type: ignore
import cv2 # type: ignore
from ultralytics import YOLO # type: ignore
import pyttsx3 # type: ignore
import threading
import time

# Initialize TTS engine
engine = pyttsx3.init()
engine.setProperty('rate', 150)

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Function to speak asynchronously (non-blocking)
def speak_async(text):
    def run():
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=run).start()

# Object detection + audio feedback
def detect_and_speak(frame, last_spoken, last_time):
    results = model(frame, stream=True)
    detected = set()

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            detected.add(label)

            # Draw bounding box
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Speak if enough time has passed and object has changed
    current_time = time.time()
    if detected and current_time - last_time > 3:
        spoken_text = ", ".join(detected)
        if spoken_text != last_spoken:
            speak_async(f"I see: {spoken_text}")
            last_spoken = spoken_text
            last_time = current_time

    return frame, last_spoken, last_time

# Streamlit UI setup
st.set_page_config(page_title="VisionMate", layout="wide")
st.title("🧠 VisionMate: Smart Assistant for the Visually Impaired")
st.markdown("Real-time object detection with voice alerts using YOLOv8 + Streamlit.")

run = st.toggle("Start Camera")

FRAME_WINDOW = st.image([])

last_spoken = ""
last_time = time.time()

# Live camera stream
if run:
    cap = cv2.VideoCapture(0)

    while run:
        ret, frame = cap.read()
        if not ret:
            st.warning("Camera not available.")
            break

        frame, last_spoken, last_time = detect_and_speak(frame, last_spoken, last_time)

        # Convert to RGB for Streamlit
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        FRAME_WINDOW.image(frame)

    cap.release()
