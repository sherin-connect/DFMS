
import os
import time
import argparse
import pyttsx3
from threading import Thread, Lock

import cv2
import dlib
import imutils
import numpy as np

from scipy.spatial import distance as dist
from imutils.video import VideoStream
from imutils import face_utils


# ============================================================
# 1. FILE PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PREDICTOR_PATH = os.path.join(
    BASE_DIR, "shape_predictor_68_face_landmarks.dat"
)

CASCADE_PATH = os.path.join(
    BASE_DIR, "haarcascade_frontalface_default.xml"
)

ESPEAK_PATH = os.path.join(
    BASE_DIR, "espeak-ng.exe"
)


# ============================================================
# 2. DETECTION SETTINGS
# ============================================================

EYE_AR_THRESH = 0.30
EYE_AR_CONSEC_FRAMES = 30

YAWN_THRESH = 20

FRAME_WIDTH = 450


# ============================================================
# 3. GLOBAL VARIABLES
# ============================================================

COUNTER = 0

alarm_status = False
alarm_status2 = False

saying = False

alarm_lock = Lock()


# ============================================================
# 4. CHECK REQUIRED FILES
# ============================================================

if not os.path.isfile(PREDICTOR_PATH):
    raise FileNotFoundError(
        f"Facial landmark model not found: {PREDICTOR_PATH}"
    )

if not os.path.isfile(CASCADE_PATH):
    raise FileNotFoundError(
        f"Haar Cascade file not found: {CASCADE_PATH}"
    )

if not os.path.isfile(ESPEAK_PATH):
    print("WARNING: espeak-ng.exe not found.")
    print("Voice alerts will be disabled.")


# ============================================================
# 5. AUDIO ALERT FUNCTION
# ============================================================


def alarm(message):
    global saying

    with alarm_lock:
        saying = True

        try:
            print("Speaking alert:", message)

            engine = pyttsx3.init("sapi5")
            engine.setProperty("volume", 1.0)
            engine.setProperty("rate", 160)

            engine.say(message)
            engine.runAndWait()
            engine.stop()

        except Exception as error:
            print("Speech error:", error)

        finally:
            saying = False


def trigger_alarm(message):
    global saying

    if saying:
        return

    Thread(
        target=alarm,
        args=(message,),
        daemon=True
    ).start()


# ============================================================
# 6. EYE ASPECT RATIO
# ============================================================

def eye_aspect_ratio(eye):

    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])

    if C == 0:
        return 0.0

    ear = (A + B) / (2.0 * C)

    return ear


# ============================================================
# 7. CALCULATE BOTH EYES
# ============================================================

def final_ear(shape):

    (left_start, left_end) = (
        face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    )

    (right_start, right_end) = (
        face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
    )

    left_eye = shape[left_start:left_end]
    right_eye = shape[right_start:right_end]

    left_ear = eye_aspect_ratio(left_eye)
    right_ear = eye_aspect_ratio(right_eye)

    ear = (left_ear + right_ear) / 2.0

    return ear, left_eye, right_eye


# ============================================================
# 8. YAWN DETECTION
# ============================================================

def lip_distance(shape):

    top_lip = shape[50:53]
    top_lip = np.concatenate(
        (top_lip, shape[61:64])
    )

    bottom_lip = shape[56:59]
    bottom_lip = np.concatenate(
        (bottom_lip, shape[65:68])
    )

    top_mean = np.mean(top_lip, axis=0)
    bottom_mean = np.mean(bottom_lip, axis=0)

    distance = abs(
        top_mean[1] - bottom_mean[1]
    )

    return distance


# ============================================================
# 9. ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "-w",
    "--webcam",
    type=int,
    default=0,
    help="Webcam index"
)

args = vars(parser.parse_args())


# ============================================================
# 10. LOAD FACE DETECTOR AND LANDMARK MODEL
# ============================================================

print("\n-> Loading face detector...")

detector = cv2.CascadeClassifier(CASCADE_PATH)

if detector.empty():
    raise RuntimeError(
        "Could not load Haar Cascade classifier."
    )

print("-> Loading facial landmark predictor...")

predictor = dlib.shape_predictor(PREDICTOR_PATH)

print("-> Models loaded successfully.")


# ============================================================
# 11. START WEBCAM
# ============================================================

print("-> Starting webcam...")

vs = VideoStream(src=args["webcam"]).start()

time.sleep(2.0)

if vs.read() is None:
    vs.stop()
    raise RuntimeError(
        "Unable to access webcam. Check camera connection."
    )

print("-> Webcam started.")
print("-> Press Q to quit.\n")


# ============================================================
# 12. MAIN DETECTION LOOP
# ============================================================

try:

    while True:

        frame = vs.read()

        if frame is None:
            print("Unable to read webcam frame.")
            break

        frame = imutils.resize(
            frame,
            width=FRAME_WIDTH
        )

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        rects = detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        # Reset yawn state when no face is detected
        if len(rects) == 0:
            COUNTER = 0
            alarm_status = False
            alarm_status2 = False

        for (x, y, w, h) in rects:

            # Draw face rectangle
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (255, 255, 0),
                2
            )

            rect = dlib.rectangle(
                int(x),
                int(y),
                int(x + w),
                int(y + h)
            )

            shape = predictor(
                gray,
                rect
            )

            shape = face_utils.shape_to_np(shape)

            # ----------------------------------------
            # EYE DETECTION
            # ----------------------------------------

            ear, left_eye, right_eye = final_ear(shape)

            # ----------------------------------------
            # YAWN DETECTION
            # ----------------------------------------

            distance = lip_distance(shape)

            # ----------------------------------------
            # DRAW EYE CONTOURS
            # ----------------------------------------

            left_hull = cv2.convexHull(left_eye)
            right_hull = cv2.convexHull(right_eye)

            cv2.drawContours(
                frame,
                [left_hull],
                -1,
                (0, 255, 0),
                1
            )

            cv2.drawContours(
                frame,
                [right_hull],
                -1,
                (0, 255, 0),
                1
            )

            # ----------------------------------------
            # DRAW MOUTH CONTOUR
            # ----------------------------------------

            lip = shape[48:60]

            cv2.drawContours(
                frame,
                [lip],
                -1,
                (0, 255, 0),
                1
            )

            # ----------------------------------------
            # DROWSINESS DETECTION
            # ----------------------------------------

            if ear < EYE_AR_THRESH:

                COUNTER += 1

                if COUNTER >= EYE_AR_CONSEC_FRAMES:

                    cv2.putText(
                        frame,
                        "DROWSINESS ALERT!",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

                    if not alarm_status:
                        alarm_status = True
                        trigger_alarm("Wake up sir")

            else:

                COUNTER = 0
                alarm_status = False

            # ----------------------------------------
            # YAWN DETECTION
            # ----------------------------------------

            if distance > YAWN_THRESH:

                cv2.putText(
                    frame,
                    "YAWN ALERT!",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

                if not alarm_status2:
                    alarm_status2 = True
                    trigger_alarm("Take some fresh air sir")

            else:

                alarm_status2 = False

            # ----------------------------------------
            # DISPLAY EAR AND YAWN VALUES
            # ----------------------------------------

            cv2.putText(
                frame,
                "EAR: {:.2f}".format(ear),
                (300, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "YAWN: {:.2f}".format(distance),
                (300, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

        # --------------------------------------------
        # DISPLAY STATUS
        # --------------------------------------------

        cv2.imshow(
            "Driver Drowsiness and Yawn Detection",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break


# ============================================================
# 13. CLEANUP
# ============================================================

except KeyboardInterrupt:

    print("\nProgram interrupted.")

finally:

    print("-> Closing webcam...")

    vs.stop()

    cv2.destroyAllWindows()

    print("-> Program stopped successfully.")
