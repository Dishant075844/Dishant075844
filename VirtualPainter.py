

import cv2
import mediapipe as mp
import time
import math
import numpy as np
import os # For handling header images

################################################################################
# Hand Tracking Module (Integrated from previous Canvas)
################################################################################

class handDetector():
    """
    Detects hands and provides landmark information.
    """
    def __init__(self, mode=False, maxHands=2, detectionCon=0.5, trackCon=0.5):
        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.mpHands = mp.solutions.hands
        # Using keyword arguments for MediaPipe Hands constructor for clarity and future compatibility
        self.hands = self.mpHands.Hands(static_image_mode=self.mode,
                                        max_num_hands=self.maxHands,
                                        min_detection_confidence=self.detectionCon,
                                        min_tracking_confidence=self.trackCon)
        self.mpDraw = mp.solutions.drawing_utils
        # IDs for the tips of the thumb, index, middle, ring, and pinky fingers
        self.tipIds = [4, 8, 12, 16, 20]
        self.lmList = [] # Initialize lmList here to ensure it always exists
        self.results = None # Initialize results to None to prevent AttributeError

    def findHands(self, img, draw=True):
        """
        Finds hands in a BGR image and draws landmarks if specified.
        Returns the image with hands detected.
        """
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)

        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(img, handLms,
                                               self.mpHands.HAND_CONNECTIONS)
        return img

    def findPosition(self, img, handNo=0, draw=True):
        """
        Finds the position of landmarks for a specific hand.
        Returns a list of landmarks and a bounding box.
        """
        xList = []
        yList = []
        bbox = (0, 0, 0, 0) # Default empty bbox
        self.lmList = [] # Clear lmList for each frame

        if self.results and self.results.multi_hand_landmarks: # Check if results exist and hands are detected
            # Ensure handNo is within the bounds of detected hands
            if handNo < len(self.results.multi_hand_landmarks):
                myHand = self.results.multi_hand_landmarks[handNo]
                for id, lm in enumerate(myHand.landmark):
                    h, w, c = img.shape
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    xList.append(cx)
                    yList.append(cy)
                    self.lmList.append([id, cx, cy])
                    if draw:
                        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)

                # Calculate bbox only if landmarks were found
                if xList and yList: # Check if lists are not empty before min/max
                    xmin, xmax = min(xList), max(xList)
                    ymin, ymax = min(yList), max(yList)
                    bbox = xmin, ymin, xmax, ymax

                    if draw:
                        cv2.rectangle(img, (xmin - 20, ymin - 20), (xmax + 20, ymax + 20),
                                      (0, 255, 0), 2)
        return self.lmList, bbox

    def fingersUp(self):
        """
        Checks which fingers are extended (up).
        Returns a list of 0s and 1s (1 for finger up, 0 for finger down).
        """
        fingers = []
        if not self.lmList: # If no landmarks, no fingers are up
            return fingers

        # Thumb (landmark 4 vs. landmark 3 for x-coordinate)
        # This logic assumes a typical hand orientation. Adjust if it doesn't work for your setup.
        # For a right hand, if tip (4) is to the right of the base (3), thumb is up.
        # For a left hand, if tip (4) is to the left of the base (3), thumb is up.
        # A more robust check might involve comparing x-coordinates relative to the wrist or using cross-product.
        # This current implementation is a common simplification.
        if self.lmList[self.tipIds[0]][1] > self.lmList[self.tipIds[0] - 1][1]:
            fingers.append(1) # Thumb is up
        else:
            fingers.append(0) # Thumb is down

        # Other 4 Fingers (landmark tip vs. landmark second joint for y-coordinate)
        for id in range(1, 5):
            # Check if tip of the finger is above the second joint (y-coordinate is smaller)
            if self.lmList[self.tipIds[id]][2] < self.lmList[self.tipIds[id] - 2][2]:
                fingers.append(1) # Finger is up
            else:
                fingers.append(0) # Finger is down
        return fingers

    def findDistance(self, p1, p2, img, draw=True, r=15, t=3):
        """
        Finds the distance between two landmarks.
        Returns the length, the image with the line/circles drawn, and a list of coordinates.
        """
        # Ensure lmList is not empty and points are valid
        if not self.lmList or p1 >= len(self.lmList) or p2 >= len(self.lmList):
            # Return default values if points are invalid or lmList is empty
            return 0, img, [0, 0, 0, 0, 0, 0]

        x1, y1 = self.lmList[p1][1:]
        x2, y2 = self.lmList[p2][1:]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        length = math.hypot(x2 - x1, y2 - y1) # Calculate length unconditionally

        if draw:
            cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), t)
            cv2.circle(img, (x1, y1), r, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (x2, y2), r, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (cx, cy), r, (0, 0, 255), cv2.FILLED)

        return length, img, [x1, y1, x2, y2, cx, cy]

################################################################################
# AI Virtual Painter Application Logic
################################################################################

# Brush and Eraser settings
brushThickness = 25
eraserThickness = 100

# Directory for header images
# IMPORTANT: You need to create a folder named 'Header' in the same directory
# as this script and place your header images (e.g., header.png, header1.png, etc.) inside it.
# These images will be used as the color palette/options at the top of the screen.
folderPath = "Header"
myList = []
overlayList = []
header = None # Initialize header to None

# Load header images
if os.path.exists(folderPath) and os.path.isdir(folderPath):
    myList = os.listdir(folderPath)
    print(f"Detected header files: {myList}")
    for imPath in myList:
        image = cv2.imread(os.path.join(folderPath, imPath))
        if image is not None:
            overlayList.append(image)
        else:
            print(f"Warning: Could not load image {imPath}. Check file path and integrity.")
    print(f"Loaded {len(overlayList)} header images.")
    if overlayList:
        header = overlayList[0] # Set initial header
    else:
        print("Error: No header images found or loaded. The application might not display the header correctly.")
else:
    print(f"Error: 'Header' folder not found at '{os.path.abspath(folderPath)}'. Please create it and add images.")

drawColor = (255, 0, 255) # Initial drawing color (Magenta)

# Webcam setup
cap = None
# Try common webcam indices
for i in range(3): # Tries indices 0, 1, 2
    print(f"Attempting to open webcam with index {i}...")
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(f"Successfully opened webcam with index {i}.")
        break
    else:
        print(f"Failed to open webcam with index {i}.")

if not cap or not cap.isOpened():
    print("Error: Could not open any webcam. Please ensure a webcam is connected and not in use by another application.")
    exit() # Exit the script if no webcam can be opened

cap.set(3, 1280) # Set width
cap.set(4, 720) # Set height

detector = handDetector(detectionCon=0.75, maxHands=1) # Use 0.75 for detection confidence
xp, yp = 0, 0 # Previous x and y coordinates for drawing
imgCanvas = np.zeros((720, 1280, 3), np.uint8) # Blank canvas for drawing

# Main loop
while True:
    # 1. Import image from webcam
    success, img = cap.read()
    if not success:
        print("Error: Could not read frame from webcam. Exiting.")
        break
    img = cv2.flip(img, 1) # Flip the image horizontally for natural interaction

    # 2. Find Hand Landmarks
    # draw=False here because we will draw custom circles/lines based on mode
    img = detector.findHands(img) # Call findHands first to populate self.results
    lmList, _ = detector.findPosition(img, draw=False)

    if len(lmList) != 0:
        # Get tip of index and middle fingers
        # Ensure lmList has enough elements before accessing
        if len(lmList) > 12: # Check if landmarks for index (8) and middle (12) finger tips exist
            x1, y1 = lmList[8][1:]  # Index finger tip
            x2, y2 = lmList[12][1:] # Middle finger tip

            # 3. Check which fingers are up
            fingers = detector.fingersUp()
            # print(fingers) # Uncomment to see finger states

            # 4. If Selection Mode - Two fingers (index and middle) are up
            if fingers[1] and fingers[2]:
                xp, yp = 0, 0 # Reset drawing coordinates when in selection mode
                cv2.rectangle(img, (x1, y1 - 25), (x2, y2 + 25), drawColor, cv2.FILLED)
                print("Selection Mode")

                # Checking for the click on header regions
                if y1 < 125: # Check if the finger is in the header region
                    if overlayList: # Ensure header images were loaded
                        if 250 < x1 < 450: # First color/option
                            header = overlayList[0]
                            drawColor = (255, 0, 255) # Magenta
                        elif 550 < x1 < 750: # Second color/option
                            header = overlayList[1]
                            drawColor = (255, 0, 0) # Blue
                        elif 800 < x1 < 950: # Third color/option
                            header = overlayList[2]
                            drawColor = (0, 255, 0) # Green
                        elif 1050 < x1 < 1200: # Eraser (Black)
                            header = overlayList[3]
                            drawColor = (0, 0, 0) # Black for eraser
            
            # 5. If Drawing Mode - Only index finger is up
            elif fingers[1] and not fingers[2]:
                cv2.circle(img, (x1, y1), 15, drawColor, cv2.FILLED)
                print("Drawing Mode")

                if xp == 0 and yp == 0: # Initialize xp, yp if starting a new stroke
                    xp, yp = x1, y1

                # Draw on the main image and on the canvas
                if drawColor == (0, 0, 0): # Eraser mode
                    cv2.line(img, (xp, yp), (x1, y1), drawColor, eraserThickness)
                    cv2.line(imgCanvas, (xp, yp), (x1, y1), drawColor, eraserThickness)
                else: # Drawing mode
                    cv2.line(img, (xp, yp), (x1, y1), drawColor, brushThickness)
                    cv2.line(imgCanvas, (xp, yp), (x1, y1), drawColor, brushThickness)

                xp, yp = x1, y1 # Update previous coordinates

            # Clear Canvas when all fingers are up (e.g., 5 fingers up)
            # This condition checks if all 5 fingers are up (1,1,1,1,1)
            elif all(f == 1 for f in fingers): # This implies all fingers are up
                print("Clearing Canvas")
                imgCanvas = np.zeros((720, 1280, 3), np.uint8) # Reset canvas to black

    # Combine the webcam image and the canvas
    # Create an inverted mask of the canvas (where drawing is black, rest is white)
    imgGray = cv2.cvtColor(imgCanvas, cv2.COLOR_BGR2GRAY)
    _, imgInv = cv2.threshold(imgGray, 50, 255, cv2.THRESH_BINARY_INV) # Pixels > 50 become 255, else 0
    imgInv = cv2.cvtColor(imgInv, cv2.COLOR_GRAY2BGR) # Convert mask back to BGR

    # Mask the original image to show only the background where there is no drawing
    img = cv2.bitwise_and(img, imgInv)
    # Add the drawing from the canvas to the masked original image
    img = cv2.bitwise_or(img, imgCanvas)

    # Setting the header image on top of the main image
    if header is not None and header.shape[0] == 125 and header.shape[1] == 1280:
        img[0:125, 0:1280] = header
    elif header is not None:
        print(f"Warning: Header image has incorrect dimensions {header.shape}. Expected (125, 1280, 3).")

    # Display the images
    cv2.imshow("AI Virtual Painter", img)
    # cv2.imshow("Canvas", imgCanvas) # Uncomment for debugging canvas
    # cv2.imshow("Inv", imgInv) # Uncomment for debugging inverted mask

    # Wait for a key press (1ms delay) and check for 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
