import cv2
from fer import FER
import csv
from datetime import datetime

# Load Haarcascade
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Initialize FER
detector = FER(mtcnn=False)

# Emotion colors
emotion_colors = {
    "happy": (0, 255, 0),
    "sad": (255, 0, 0),
    "angry": (0, 0, 255),
    "surprise": (0, 255, 255),
    "neutral": (255, 255, 255)
}

# Create CSV file
file = open("emotion_log.csv", mode="a", newline="")
writer = csv.writer(file)

# Write header (only once)
writer.writerow(["Time", "Emotion", "Confidence"])

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera not working ❌")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        try:
            emotions = detector.detect_emotions(face)

            if emotions:
                emotion_dict = emotions[0]["emotions"]
                emotion = max(emotion_dict, key=emotion_dict.get)
                score = emotion_dict[emotion]
                text = f"{emotion} ({round(score,2)})"
                color = emotion_colors.get(emotion, (0, 255, 0))

                # Save data
                current_time = datetime.now().strftime("%H:%M:%S")
                writer.writerow([current_time, emotion, round(score, 2)])

            else:
                text = "No emotion"
                color = (0, 255, 0)

        except:
            text = "Error"
            color = (0, 255, 0)

        # Draw face box
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        # Background for text
        (text_width, text_height), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)

        cv2.rectangle(frame,
                      (x, y - text_height - 10),
                      (x + text_width, y),
                      color, -1)

        # Text
        cv2.putText(frame, text, (x, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 0, 0), 2)

    # Show window
    cv2.imshow("Emotion Detection", frame)

    # Press q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release everything
cap.release()
file.close()
cv2.destroyAllWindows()