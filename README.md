# 🎭 Emotion Detection System using AI

## 📌 Project Overview
This project detects human emotions in real-time using facial expressions captured from a webcam.

## ⚙️ Technologies Used
- Python
- OpenCV
- TensorFlow
- FER (Facial Emotion Recognition)
- NumPy

## 🚀 How It Works
1. Webcam captures real-time video.
2. OpenCV detects the face using Haar Cascade.
3. The detected face is sent to a deep learning model (FER).
4. The model predicts emotions like Happy, Sad, Angry, etc.
5. Result is displayed on the screen.

## 📊 Features
- Real-time face detection
- Emotion classification
- Live webcam processing
- Emotion logging (CSV support)

## 📁 Project Structure
- detect_face.py → Main code
- haarcascade_frontalface_default.xml → Face detection model
- emotion_log.csv → Stored emotion data
- requirements.txt → Python dependencies

## 👨‍💻 Author
Divya Sri