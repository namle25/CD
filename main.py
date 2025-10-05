# -----------------------------------------------------------------------------
# Main function for the driver's fatigue level estimation algorithm
# -----------------------------------------------------------------------------
# Author: Daniel Oliveira
# https://github.com/danielsousaoliveira
# -----------------------------------------------------------------------------

import cv2
from utils import *
from detection.face import *
from detection.pose import *
from state import *
import mediapipe as mp
import time
import sys
import os
try:
    import winsound
    _HAS_WINSOUND = True
except ImportError:
    winsound = None
    _HAS_WINSOUND = False


def play_alert_sound():
    """Play a short alert sound without needing an external audio file."""

    if _HAS_WINSOUND:
        winsound.Beep(1000, 500)
    else:
        # Fallback for non-Windows platforms without winsound: terminal bell
        print('\a', end='')

# -----------------------------------------------------------------------------
# Main Function
# -----------------------------------------------------------------------------

def main():

    """ Main function to monitor the driver's state and detect signs of drowsiness.

    This function records video using the provided camera, analyzes the frames to estimate the head pose and facial landmarks, 
    and then assesses the driver's condition using a variety of facial indicators such eye openness, lip position, and head pose. 
    An alert is sent if the driver exhibits indicators of sleepiness.

    """

    # Thresholds defined for driver state evaluation
    marThresh = 0.7
    marThresh2 = 0.15
    headThresh = 6
    earThresh = 0.28
    blinkThresh = 10
    gazeThresh = 5

    # Choose video source: prefer a command-line argument. If none provided, use webcam (index 0).
    # Usage examples:
    #   python main.py                -> uses default webcam (0)
    #   python main.py 0              -> uses webcam index 0
    #   python main.py path\to\video  -> uses the provided video file
    video_source = None
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        # if the argument is all digits treat it as a camera index
        if arg.isdigit():
            video_source = int(arg)
        else:
            video_source = arg
            if not os.path.exists(video_source):
                print(f"Video file not found: {video_source}")
                print("Provide a valid path or run without arguments to use the webcam.")
                sys.exit(1)
    else:
        video_source = 0

    # On Windows prefer DirectShow backend for webcams to avoid some locking/delay issues
    if os.name == 'nt' and isinstance(video_source, int):
        cap = cv2.VideoCapture(video_source, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print(f"Error opening video stream or file: {video_source}")
        print("If using a webcam try: python main.py 0")
        print("If using a video file, provide the absolute path: python main.py C:\\path\\to\\video.avi")
        sys.exit(1)

    faceMesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)

    captureFps = cap.get(cv2.CAP_PROP_FPS)
    if captureFps <= 0:
        captureFps = 30.0  # Default FPS for webcam if not detected

    driverState = DriverState(marThresh, marThresh2, headThresh, earThresh, blinkThresh, gazeThresh)
    headPose = HeadPose(faceMesh)
    faceDetector = FaceDetector(faceMesh, captureFps, marThresh, marThresh2, headThresh, earThresh, blinkThresh)


    startTime = time.time()
    drowsinessCounter = 0

    alert_triggered = False

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            break
        
        frame, results = headPose.process_image(frame)
        frame = headPose.estimate_pose(frame, results, True)
        roll, pitch, yaw = headPose.calculate_angles()

        frame, sleepEyes, mar, gaze, yawning, baseR, baseP, baseY, baseG = faceDetector.evaluate_face(frame, results, roll, pitch, yaw, True)

        frame, state = driverState.eval_state(frame, sleepEyes, mar, roll, pitch, yaw, gaze, yawning, baseR, baseP, baseG)

        normalized_state = state.strip().lower() if isinstance(state, str) else ""
        is_drowsy_state = normalized_state in {"drowsy", "buon ngu"}

        # Update drowsiness counter depending on current state
        if is_drowsy_state:
            drowsinessCounter += 1
        else:
            drowsinessCounter = 0

        drowsinessTime = drowsinessCounter / captureFps

        # Reset the tracking window every minute to avoid unbounded counters
        if time.time() - startTime >= 60:
            drowsinessCounter = 0
            startTime = time.time()
    
        cv2.imshow('Driver State Monitoring', frame)

        # Alert if the driver is showing signs of drowsiness for more than 2 seconds
        if is_drowsy_state and drowsinessTime >= 2:
            if not alert_triggered:
                print("NGUOI DUNG DANG HIEN THI DAU HIEU BUON NGU. GUI CANH BAO")
                play_alert_sound()
                alert_triggered = True
        elif not is_drowsy_state:
            alert_triggered = False

        if cv2.waitKey(10) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()









