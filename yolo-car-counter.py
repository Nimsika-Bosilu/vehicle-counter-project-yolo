import numpy as np
from ultralytics import YOLO
import cv2
import cvzone
import math
from sort import*
model = YOLO("../Yolo-Weights/yolo26x.pt")
# cap = cv2.VideoCapture(0)
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

cap = cv2.VideoCapture("videos/cars.mp4")

classNames = [
    "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "sofa", "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush"
]

mask = cv2.imread("mask.png")
tracker = Sort(max_age=20,min_hits=3,iou_threshold=0.3)
limits = [304,370,730,370]
totalCount = set()
while True:
    success, frame = cap.read()
    imgRegion = cv2.bitwise_and(frame, mask)
    result = model(imgRegion, True)
    detections = np.empty((0,5))
    for r in result:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            w, h = x2 - x1, y2 - y1
            bbox = [x1, y1, w, h]

            cls = int(box.cls[0])
            currentClass = classNames[cls]
            conf = math.ceil((box.conf[0] * 100)) / 100
            if currentClass == "car" or currentClass == "truck" or currentClass == "bus" or currentClass == "motorbike" and conf > 0.3:
                # cvzone.putTextRect(frame, f'{currentClass} {conf}', (max(0, x1), max(35, y1)), scale=0.6, thickness=1, offset=3)
                # cvzone.cornerRect(frame, bbox,l=9, rt=5)
                currentArray = np.array([x1, y1, x2, y2,conf])
                detections = np.vstack((detections, currentArray))
    resultTracker=tracker.update(detections)
    cv2.line(frame,(limits[0],limits[1]),(limits[2],limits[3]),(0,0,255),2)
    for r in resultTracker:
        x1, y1, x2, y2 , id = r
        print(r)
        id = int(id)
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        w, h = x2 - x1, y2 - y1
        bbox = [x1, y1, w, h]
        cvzone.cornerRect(frame, bbox, l=9, rt=2 ,colorR=(255,0,0))
        cvzone.putTextRect(frame, f'{currentClass} {id}', (max(0, x1), max(35, y1)), scale=1, thickness=1, offset=10)
        cx,cy = x1+w//2,y1+h//2
        cv2.circle(frame, (int(cx),int(cy)), 5, (0,0,255), cv2.FILLED)
        if limits[0]<cx<limits[2] and limits[1]-20<cy<limits[3]+20:
            totalCount.add(id)
            cvzone.putTextRect(frame,f'Count: {len(totalCount)}',(50,50))
            cvzone.cornerRect(frame, bbox, l=9, rt=2, colorR=(0, 255, 0))


    cv2.imshow("YOLO", frame)
    cv2.waitKey(0)


