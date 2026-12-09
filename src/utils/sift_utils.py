import cv2 as cv
import numpy as np

from src.utils.image_utils import to_gray


# Las imagenes llegan como las tiene la aplicacion (gris, RGB o RGBA) y se devuelven en RGB


def gray_uint8(img):
    # OpenCV necesita uint8; algunos resultados de la aplicacion son float
    return np.clip(np.rint(to_gray(img)), 0, 255).astype(np.uint8)


def key_points(img):
    gray = gray_uint8(img)

    sift = cv.SIFT_create()
    kp = sift.detect(gray, None)

    out = cv.drawKeypoints(gray, kp, None, flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    return cv.cvtColor(out, cv.COLOR_BGR2RGB)


def match(img_1, img_2, threshold, keypoints_1=None, descriptors_1=None):
    gray_1 = gray_uint8(img_1)
    gray_2 = gray_uint8(img_2)

    sift = cv.SIFT_create()

    if keypoints_1 is None:
        keypoints_1, descriptors_1 = sift.detectAndCompute(gray_1, None)
    keypoints_2, descriptors_2 = sift.detectAndCompute(gray_2, None)

    # Sin descriptores en alguna de las dos imagenes no hay nada que comparar
    if descriptors_1 is None or descriptors_2 is None:
        matches = []
    else:
        bf = cv.BFMatcher_create(cv.NORM_L2, crossCheck=False)
        matches = bf.match(descriptors_1, descriptors_2)
    valid_matches = sorted([m for m in matches if m.distance <= threshold], key=lambda x: x.distance)
    ratio = len(valid_matches) / len(matches) if len(matches) > 0 else 0

    return gray_1, gray_2, keypoints_1, descriptors_1, keypoints_2, valid_matches, ratio


def sift(img_1, img_2, threshold, m=10, keypoints_1=None, descriptors_1=None):
    gray_1, gray_2, keypoints_1, descriptors_1, keypoints_2, valid_matches, ratio = \
        match(img_1, img_2, threshold, keypoints_1, descriptors_1)

    img_3 = cv.drawMatches(gray_1, keypoints_1, gray_2, keypoints_2, valid_matches[:m], None, flags=2)

    return cv.cvtColor(img_3, cv.COLOR_BGR2RGB), ratio, keypoints_1, descriptors_1


def sift_detector(img_1, img_2, threshold, n, m=10, keypoints_1=None, descriptors_1=None):
    gray_1, gray_2, keypoints_1, descriptors_1, keypoints_2, valid_matches, ratio = \
        match(img_1, img_2, threshold, keypoints_1, descriptors_1)

    frame = gray_2.copy()
    # Con mas de n coincidencias se marca el rectangulo que las contiene
    if len(valid_matches) > n:
        p1, p2 = get_rectangle(valid_matches, keypoints_2, frame.shape[1], frame.shape[0])
        frame = cv.rectangle(frame, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), 255, 2)
    img_3 = cv.drawMatches(gray_1, keypoints_1, frame, keypoints_2, valid_matches[:m], None, flags=2)

    return cv.cvtColor(img_3, cv.COLOR_BGR2RGB), ratio, keypoints_1, descriptors_1


def get_rectangle(valid_matches, keypoints_2, width, height):
    tl_x = width
    tl_y = height
    br_x = -1
    br_y = -1
    for valid_match in valid_matches:
        keypoint = keypoints_2[valid_match.trainIdx]
        tl_x = min(tl_x, keypoint.pt[0])
        br_x = max(br_x, keypoint.pt[0])
        tl_y = min(tl_y, keypoint.pt[1])
        br_y = max(br_y, keypoint.pt[1])

    return (tl_x, tl_y), (br_x, br_y)
