import os
import cv2
import numpy as np
from typing import Optional

from .database import DataBase
from model.face import RetinaFace, ArcFace, Landmark
from model.tracking import BYTETracker

class Pipeline:
    def __init__(
            self,
            retina_model_name: str = 'retina_s',
            arcface_model_name: str = 'arcface_s',
            landmark_model_name: str = '2d',
            **kwargs
            ) -> None:
        self.retina_face = RetinaFace(retina_model_name)
        self.arc_face = ArcFace(arcface_model_name)
        self.landmark = Landmark(landmark_model_name)
        self.data_path = kwargs.get('data_path', './data')
        self.database = DataBase(self.data_path)
        self.tracker = BYTETracker() if kwargs.get('tracking', True) else None
        self.kwargs = kwargs

        self.database.reload(self.retina_face, self.arc_face)

    def reload(self) -> None:
        self.database.reload(self.retina_face, self.arc_face)

    def check_face(self, img: np.ndarray, num_face: Optional[int] = None, thresh_angle: Optional[int] = None):
        num_face = num_face or self.kwargs.get('max_face', -1)
        thresh_angle = thresh_angle or self.kwargs.get('thresh_angle', 180)

        boxes, kpoints = self.retina_face.detect(img, max_num=num_face)

        if self.tracker:
            boxes, kpoints = self.__tracking_face(img, boxes, kpoints)

        idx = self.__check_angle_emb(img, boxes, thresh_angle)

        userIDs = []
        for kpoint in kpoints[idx]:
            emb = self.arc_face.get(img, kpoint)

            userID = self.database.find(emb)
            if userID:
                userIDs.append(userID)
            else:
                userIDs.append('Strange')

        return userIDs, boxes[idx], kpoints[idx]
    
    def __tracking_face(self, img: np.ndarray, boxes: np.ndarray, kpoints: np.ndarray):
        tboxes, _ = self.tracker.predict(img, boxes)
        tkpoints = np.zeros(tboxes.shape[0])
        for i, val in enumerate(tboxes):
            d = np.sum(np.abs(val-boxes[:, :-1]), axis=1)
            tkpoints[i] = kpoints[np.argmin(d)]

        return tboxes, tkpoints
    
    def __check_angle_emb(self, img: np.ndarray, boxes: np.ndarray, thresh: np.ndarray):
        idxs = []
        for idx, box in enumerate(boxes):
            land = self.landmark.get(img, box)
            angle = self.landmark.get_face_angle(img, land, False)[1]

            if abs(angle) < thresh:
                idxs.append(idx)

        return idxs
    
    def add_new_face(self, userID: str, img: np.ndarray):
        _, keypoint_data = self.retina_face.detect(img, max_num=1)

        if len(keypoint_data):
            emb_data = self.arc_face.get(img, keypoint_data[0])

            self.database.add_new_face(userID, emb_data)
            
            cv2.imwrite(os.path.join(self.data_path, f'{userID}.jpg'), img)
