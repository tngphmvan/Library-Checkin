import cv2

from config import *
from utils import Pipeline, Draw

import argparse

parser = argparse.ArgumentParser(description='Chooose option')
parser.add_argument('-m', '--max_face', type=int, default=-1)
parser.add_argument('-ta', '--thresh_angle', type=int, default=20)
args = parser.parse_args()

pipeline = Pipeline(**cfg)

cap = cv2.VideoCapture(0)
while True:
    _, frame = cap.read()
    frame = cv2.flip(frame, 1)

    userIDs, boxes, kpoints = pipeline.check_face(frame, num_face=args.max_face, thresh_angle=args.thresh_angle)
    Draw.draw_all(frame, userIDs, boxes, kpoints)

    cv2.imshow('test', frame)

    if cv2.waitKey(1) & 0xFF == ord('x'):
        break

cap.release()
cv2.destroyAllWindows()
