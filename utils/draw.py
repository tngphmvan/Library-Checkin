import cv2

class Draw:
    @staticmethod
    def draw_all(img, userIDs, boxes, kpoints):
        for id, box, kpoint in zip(userIDs, boxes, kpoints.astype(int)):
            color_text = ((0, 0, 255), (0, 255, 0))[id != 'Strange']

            cv2.putText(img, id, (int(box[0]), int(box[1])-10), cv2.FONT_HERSHEY_COMPLEX, 1, color_text, 2)
            Draw.draw_fancy_box(img, box[:2], box[2:-1])

            for it in kpoint:
                cv2.circle(img, it, 3, (0,0,255), -1)

    @staticmethod
    def draw_fancy_box(img, pt1, pt2, color=(127, 255, 255), thickness=2, r=10) -> None:
        """Draw fancy box for face

        Args:
            img (np.ndarray): image
            pt1 (tuple): top left point
            pt2 (tuple): button right point
            color (tuple): RGB color code
            thickness (int): thickness
            r (int): elip's of radius in corner
        """
        x1, y1 = map(int, pt1)
        x2, y2 = map(int, pt2)

        # len starting corner point
        lx = (x2 - x1 - 2*r)//4
        ly = (y2 - y1 - 2*r)//4

        # Top left
        cv2.line(img, (x1 + r, y1), (x1 + r + lx, y1), color, thickness)
        cv2.line(img, (x1, y1 + r), (x1, y1 + r + ly), color, thickness)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)

        # Top right
        cv2.line(img, (x2 - r, y1), (x2 - r - lx, y1), color, thickness)
        cv2.line(img, (x2, y1 + r), (x2, y1 + r + ly), color, thickness)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)

        # Bottom left
        cv2.line(img, (x1 + r, y2), (x1 + r + lx, y2), color, thickness)
        cv2.line(img, (x1, y2 - r), (x1, y2 - r - ly), color, thickness)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness)

        # Bottom right
        cv2.line(img, (x2 - r, y2), (x2 - r - lx, y2), color, thickness)
        cv2.line(img, (x2, y2 - r), (x2, y2 - r - ly), color, thickness)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness)
