# Importing necessary libraries
import cv2
import numpy as np
import dlib
from imutils import face_utils
from playsound import playsound  # Importing the playsound library

# Initializing the camera and taking the instance
cap = cv2.VideoCapture(0)

# Check if the camera opened successfully
if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

# Initializing the face detector and landmark detector
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# Status marking for current state
sleep = 0
drowsy = 0
active = 0
status = ""
color = (0, 0, 0)

# Load sound files
sleep_sound = "sleep_alert.mp3"  # Path to sleep alert sound file
drowsy_sound = "drowsy_alert.mp3"  # Path to drowsy alert sound file

# Function to compute Euclidean distance between two points
def compute(ptA, ptB):
    dist = np.linalg.norm(ptA - ptB)
    return dist

# Function to determine whether the eye is blinked based on landmarks
def blinked(a, b, c, d, e, f):
    up = compute(b, d) + compute(c, e)
    down = compute(a, f)
    ratio = up / (2.0 * down)

    # Checking if it is blinked
    if ratio > 0.25:
        return 2
    elif ratio > 0.21 and ratio <= 0.25:
        return 1
    else:
        return 0


while True:
    ret, frame = cap.read()  # Capture frame-by-frame
    if not ret:
        print("Error: Could not read frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # Convert to grayscale for better detection

    faces = detector(gray)  # Detect faces in the frame
    face_frame = frame.copy()  # Copy the frame to draw landmarks

    # Check if any faces are detected
    if len(faces) > 0:
        # Detected face in faces array
        for face in faces:
            x1 = face.left()
            y1 = face.top()
            x2 = face.right()
            y2 = face.bottom()

            cv2.rectangle(face_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Draw a rectangle around the face

            landmarks = predictor(gray, face)
            landmarks = face_utils.shape_to_np(landmarks)  # Convert the landmarks to NumPy array

            # Left and right eye blink detection using landmarks
            left_blink = blinked(landmarks[36], landmarks[37], landmarks[38], landmarks[41], landmarks[40], landmarks[39])
            right_blink = blinked(landmarks[42], landmarks[43], landmarks[44], landmarks[47], landmarks[46], landmarks[45])
            
            # Now judge the eye blink status and assign activity state
            if left_blink == 0 or right_blink == 0:
                sleep += 1
                drowsy = 0
                active = 0
                if sleep > 6:
                    status = "SLEEPING !!!"
                    color = (255, 0, 0)
                    playsound(sleep_sound)  # Play sound alert for sleeping

            elif left_blink == 1 or right_blink == 1:
                sleep = 0
                active = 0
                drowsy += 1
                if drowsy > 6:
                    status = "Drowsy !"
                    color = (0, 0, 255)
                    playsound(drowsy_sound)  # Play sound alert for drowsiness

            else:
                drowsy = 0
                sleep = 0
                active += 1
                if active > 6:
                    status = "Active :)"
                    color = (0, 255, 0)
            
            # Display the status on the frame
            cv2.putText(frame, status, (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

            # Draw the landmarks on the face
            for n in range(0, 68):
                (x, y) = landmarks[n]
                cv2.circle(face_frame, (x, y), 1, (255, 255, 255), -1)

    # Display the resulting frame with status and face landmarks
    cv2.imshow("Frame", frame)
    cv2.imshow("Result of detector", face_frame)

    key = cv2.waitKey(1)
    if key == 27:  # ASCII for ESC key to exit the loop
        break

# Release the camera and destroy all OpenCV windows
cap.release()
cv2.destroyAllWindows()
