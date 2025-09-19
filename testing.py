import cv2
import mediapipe as mp

# --- Initialization ---

# Initialize MediaPipe Hands solution
mp_hands = mp.solutions.hands
# The 'Hands' class is the core of the hand tracking.
# - static_image_mode=False: Suited for video streams.
# - max_num_hands=2: Track up to two hands.
# - min_detection_confidence=0.5: Minimum confidence value for hand detection.
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Initialize MediaPipe Drawing utilities to draw landmarks and connections
mp_drawing = mp.solutions.drawing_utils

# --- Main Program ---

# 1. Start video capture from the default webcam (index 0)
cap = cv2.VideoCapture(0)

print("Starting camera feed. Press 'q' to quit.")

# Main loop to process video frames
while cap.isOpened():
    # 2. Read a frame from the webcam
    success, frame = cap.read()
    if not success:
        print("Ignoring empty camera frame.")
        continue

    # 3. Flip the frame horizontally for a natural mirror-view effect
    frame = cv2.flip(frame, 1)

    # 4. Convert the BGR image to RGB for MediaPipe processing
    # OpenCV reads images in BGR format, but MediaPipe requires RGB.
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # 5. Process the frame to find hand landmarks
    results = hands.process(rgb_frame)

    # 6. Draw the hand annotations on the original frame
    if results.multi_hand_landmarks:
        # Loop through each detected hand
        for hand_landmarks in results.multi_hand_landmarks:
            # mp_drawing.draw_landmarks will draw the 21 points and connect them
            mp_drawing.draw_landmarks(
                frame,                  # Image to draw on
                hand_landmarks,         # Landmark coordinates
                mp_hands.HAND_CONNECTIONS # Lines connecting the landmarks
            )

    # 7. Display the final image in a window
    cv2.imshow('Hand Movement Tracker 🖐️', frame)

    # 8. Check for 'q' key press to quit the program
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

# --- Cleanup ---
print("Closing resources.")
cap.release()
cv2.destroyAllWindows()