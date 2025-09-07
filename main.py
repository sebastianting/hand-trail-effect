import cv2 
from cvzone.PoseModule import PoseDetector 
import math
import numpy as np

cap = cv2.VideoCapture(1)
detector = PoseDetector(detectionCon=0.7, trackCon=0.7)

trail_img = np.zeros((480, 640, 3), np.uint8)

while True:
    ret, img = cap.read()
    if not ret:
        break

    img = cv2.resize(img,(640,480))
    img = detector.findPose(img,draw=False)
    lmList, bboxInfo = detector.findPosition(img, draw=False, bboxWithHands=False)

    if lmList:
        shoulder_r = lmList[11]
        elbow_r = lmList[13]
        wrist_r = lmList[15]

        x_shoulder, y_shoulder = shoulder_r[0:2]
        x_elbow, y_elbow = elbow_r[0:2] 
        x_wrist, y_wrist = wrist_r[0:2]

        cv2.circle(img, (x_shoulder, y_shoulder), 10, (0, 255, 255), cv2.FILLED)
        cv2.circle(img, (x_elbow, y_elbow), 10, (0, 255, 255), cv2.FILLED)
        cv2.circle(img, (x_wrist, y_wrist), 10, (0, 255, 255), cv2.FILLED)

    combined_img = cv2.addWeighted(img, 0.7, trail_img, 0.3, 0)
    trail_img = cv2.addWeighted(trail_img, 0.95, np.zeros_like(trail_img), 0.05, 0)

    cv2.imshow("Image with Trail", combined_img)
    cv2.waitKey(1)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
