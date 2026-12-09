import math

from PIL import Image, ImageDraw
import numpy as np

from collections import deque

from numpy import copy, int32, uint8
from scipy import ndimage

from src.utils.image_utils import to_gray, to_rgb
from src.utils.mask_utils import fill_outer_matrix, sobel_vertical_mask, sobel_horizontal_mask, gaussian_mask


def susan_filter_together(img, t):
    borders, corners = susan(img, t)
    new_img = to_rgb(img)
    for i in range(0, len(img)):
        for j in range(0, len(img[0])):
            border = borders[i][j]
            corner = corners[i][j]
            if border[0] == 0 and border[1] == 255 and border[2] == 0:
                new_img[i][j] = border
            if corner[0] == 255 and corner[1] == 0 and corner[2] == 0:
                new_img[i][j] = corner

    return new_img.astype(uint8)
        

def susan_filter_apart(img, t):
    borders, corners = susan(img, t)
    new_img = to_rgb(img)
    border_img = copy(new_img)
    corner_img = copy(new_img)
    for i in range(0, len(img)):
        for j in range(0, len(img[0])):
            border = borders[i][j]
            corner = corners[i][j]
            if (border[0] == 0 and border[1] == 255 and border[2] == 0):
                border_img[i][j] = border
            if (corner[0] == 255 and corner[1] == 0 and corner[2] == 0):
                corner_img[i][j] = corner


    return border_img.astype(uint8), corner_img.astype(uint8)


def susan(img, t):
    img = to_gray(img)
    mask = susan_mask()
    borders = np.zeros((img.shape[0], img.shape[1], 3))
    corners = np.zeros((img.shape[0], img.shape[1], 3))
    aux_img = fill_outer_matrix(img, 7)
    for i in range(0, len(img)):
        end_aux_col = i + 7
        for j in range(0, len(img[0])):
            end_aux_row = j + 7
            s = calculate_s(aux_img[i: end_aux_col, j: end_aux_row], mask, t)
            error_allowed = (0.75 - 0.5) / 2
            if 0.5 - error_allowed <= s < 0.5 + error_allowed:
                borders[i][j] = [0, 255, 0]
            if 0.5 + error_allowed <= s <= 0.75 + error_allowed:
                corners[i][j] = [255, 0, 0]
    return borders, corners


def susan_mask():
    mask = np.asarray(
        [
            [0, 0, 1, 1, 1, 0, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 0, 1, 1, 1, 0, 0],
        ]
    )
    return mask


def calculate_s(img, mask, t):
    r0 = np.full(mask.shape, img[3][3]).astype(int32)
    aux = copy(img).astype(int32)
    re = np.subtract(aux, r0)
    subs = np.absolute(re)
    c = np.where(subs < t, 1, 0)
    applied = c * mask
    n = np.sum(applied)
    return 1 - (n / 37)


def canny(img, t1, t2):
    """Bordes de Canny. t1 < t2 son umbrales sobre la magnitud del gradiente en la escala 0-255."""
    img = to_gray(img)
    gy = sobel_vertical_mask(img, normalize_result=False)
    gx = sobel_horizontal_mask(img, normalize_result=False)
    # La magnitud maxima de Sobel es 4 * 255 * sqrt(2)
    magnitude = np.sqrt(gx ** 2 + gy ** 2) * 255 / (4 * 255 * math.sqrt(2))

    # Supresion de no maximos: se compara contra las magnitudes originales, no contra las ya suprimidas.
    # Vecinos (anterior, siguiente) en la direccion del gradiente.
    neighbours = {0: ((0, -1), (0, 1)), 45: ((1, -1), (-1, 1)), 90: ((-1, 0), (1, 0)), 135: ((-1, -1), (1, 1))}
    angles = angles_matrix(gx, gy)
    height, width = magnitude.shape
    g = np.zeros(magnitude.shape)
    for i in range(height):
        for j in range(width):
            value = magnitude[i][j]
            if value == 0:
                continue
            (di1, dj1), (di2, dj2) = neighbours[angles[i][j]]
            before = magnitude[i + di1][j + dj1] if 0 <= i + di1 < height and 0 <= j + dj1 < width else 0
            after = magnitude[i + di2][j + dj2] if 0 <= i + di2 < height and 0 <= j + dj2 < width else 0
            # Con dos pixeles iguales (borde simetrico) queda solo uno
            if before > value or after >= value:
                continue
            g[i][j] = value

    # Umbral con histeresis: los debiles quedan si estan conectados (8 vecinos) a un borde fuerte
    ans = np.zeros(img.shape)
    queue = deque()
    for i in range(height):
        for j in range(width):
            if g[i][j] >= t2:
                ans[i][j] = 255
                queue.append((i, j))
    while queue:
        i, j = queue.popleft()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                ni, nj = i + di, j + dj
                if 0 <= ni < height and 0 <= nj < width and ans[ni][nj] == 0 and t1 < g[ni][nj] < t2:
                    ans[ni][nj] = 255
                    queue.append((ni, nj))

    return ans.astype(uint8)


def angles_matrix(gx, gy):
    angles = []
    for i in range(len(gx)):
        angles.append([])
        for j in range(len(gx[0])):
            if gx[i][j] == 0:
                angles[i].append(90)
            else:
                angle = math.atan2(gy[i][j], gx[i][j])
                angle = angle_to_direction(angle)
                angles[i].append(angle)
    return angles


def angle_to_direction(angle_in_rad):
    angle = math.degrees(angle_in_rad)
    if angle < 0:
        angle += 360
    if angle >= 180:
        angle -= 180
    interval = 22.5
    if angle < interval or 180 - interval <= angle < 180:
        return 0
    elif 45 - interval <= angle < 45 + interval:
        return 135
    elif 90 - interval <= angle < 90 + interval:
        return 90
    elif 135 - interval <= angle < 135 + interval:
        return 45

def active_contours(img, left, up, right, down, avg_obj_color, epsilon, max_iterations):
    obj_mark = -3
    lin_mark = -1
    lout_mark = 1
    bg_mark = 3
    marks, lin, lout = initialize_marks(img, left, up, right, down, obj_mark, lin_mark, lout_mark, bg_mark)
    i = 0
    while not has_finished_active_contours(img, avg_obj_color, epsilon, lin, lout) and i < max_iterations:
        active_contours_iteration(img, avg_obj_color, epsilon, marks, lout, lin, lout_mark, lin_mark, obj_mark, bg_mark)
        i += 1
    new_img = to_rgb(img)
    for i in range(0, len(img)):
        for j in range(0, len(img[0])):
            if (i, j) in lin:
                new_img[i][j] = [255, 0, 0]
            elif (i, j) in lout:
                new_img[i][j] = [0, 0, 255]

    return new_img.astype(uint8)


def active_contours_vid(img, marks, lin, lout, avg_obj_color, epsilon, max_iterations):
    obj_mark = -3
    lin_mark = -1
    lout_mark = 1
    bg_mark = 3
    i = 0
    while not has_finished_active_contours(img, avg_obj_color, epsilon, lin, lout) and i < max_iterations:
        active_contours_iteration(img, avg_obj_color, epsilon, marks, lout, lin, lout_mark, lin_mark, obj_mark, bg_mark)
        i += 1
    new_img = to_rgb(img)
    for i in range(0, len(img)):
        for j in range(0, len(img[0])):
            if (i, j) in lin:
                new_img[i][j] = [255, 0, 0]
            elif (i, j) in lout:
                new_img[i][j] = [0, 0, 255]

    return new_img.astype(uint8), marks, lin, lout


def active_contours_iteration(img, avg_obj_color, epsilon, marks, lout, lin, lout_mark, lin_mark, obj_mark, bg_mark):
    expand_curve(img, avg_obj_color, epsilon, marks, lout, lin, lin_mark, lout_mark, bg_mark)
    aux_lin = list(lin)
    for pixel in aux_lin:
        if not is_touching_lout(pixel, marks, lout_mark):
            marks[pixel[0]][pixel[1]] = obj_mark
            lin.remove(tuple(pixel))
    contract_curve(img, avg_obj_color, epsilon, marks, lout, lin, lin_mark, lout_mark, obj_mark)
    aux_lout = list(lout)
    for pixel in aux_lout:
        if not is_touching_lin(pixel, marks, lin_mark):
            marks[pixel[0]][pixel[1]] = bg_mark
            lout.remove(tuple(pixel))


def harris(img, threshold):
    corners = harris_corners(img, threshold)
    new_img = to_rgb(img)
    for i in range(0, len(img)):
        for j in range(0, len(img[0])):
            corner = corners[i][j]
            if corner[0] == 255 and corner[1] == 0 and corner[2] == 0:
                new_img[i][j] = corner
    return new_img.astype(uint8)


def smooth(values, deviation):
    # Suavizado gaussiano en punto flotante (el filtro de imagenes devuelve uint8 y recortaria los productos)
    mask = gaussian_mask(deviation)
    return ndimage.convolve(values, mask / mask.sum(), mode='reflect')


def harris_corners(img, threshold):
    """Esquinas de Harris. threshold va de 0 a 255 sobre R escalado para que la esquina mas fuerte valga 255."""
    img = to_gray(img)
    deviation = 2
    ix = sobel_horizontal_mask(img, False)
    iy = sobel_vertical_mask(img, False)
    ix2 = smooth(ix * ix, deviation)
    iy2 = smooth(iy * iy, deviation)
    ixy = smooth(ix * iy, deviation)
    trace = ix2 + iy2
    r = ix2 * iy2 - ixy * ixy - 0.04 * trace * trace
    if r.max() > 0:
        r = r * 255 / r.max()
    corners = np.zeros((img.shape[0], img.shape[1], 3))
    win_size = 1
    for i in range(len(r)):
        min_i = max(0, i - win_size)
        max_i = min(len(corners) - 1, i + win_size)
        for j in range(len(r[i])):
            if r[i][j] > threshold:
                min_j = max(0, j - win_size)
                max_j = min(len(corners[0]) - 1, j + win_size)
                for win_i in range(min_i, max_i + 1):
                    for win_j in range(min_j, max_j + 1):
                        corners[win_i][win_j] = [255, 0, 0]

    return corners.astype(uint8)


def fd(pixel_color, avg_obj_color, epsilon):
    if isinstance(pixel_color, int):
        if abs(pixel_color - avg_obj_color) < epsilon:
            return 1
        else:
            return -1
    else:
        if np.linalg.norm(pixel_color - avg_obj_color) < epsilon:
            return 1
        else:
            return -1


def is_touching_lout(pixel, marks, lout_mark):
    if pixel[0] - 1 >= 0:
        if marks[pixel[0] - 1][pixel[1]] == lout_mark:
            return True
    if pixel[0] + 1 < len(marks):
        if marks[pixel[0] + 1][pixel[1]] == lout_mark:
            return True
    if pixel[1] - 1 >= 0:
        if marks[pixel[0]][pixel[1] - 1] == lout_mark:
            return True
    if pixel[1] + 1 < len(marks[0]):
        if marks[pixel[0]][pixel[1] + 1] == lout_mark:
            return True
    return False

def is_touching_lin(pixel, marks, lin_mark):
    if pixel[0] - 1 >= 0:
        if marks[pixel[0] - 1][pixel[1]] == lin_mark:
            return True
    if pixel[0] + 1 < len(marks):
        if marks[pixel[0] + 1][pixel[1]] == lin_mark:
            return True
    if pixel[1] - 1 >= 0:
        if marks[pixel[0]][pixel[1] - 1] == lin_mark:
            return True
    if pixel[1] + 1 < len(marks[0]):
        if marks[pixel[0]][pixel[1] + 1] == lin_mark:
            return True

    return False


def initialize_marks(img, left, up, right, down, obj_mark=-3, lin_mark=-1, lout_mark=1, bg_mark=3):
    marks = np.zeros((img.shape[0], img.shape[1]), dtype=np.int8)
    lout = set()
    lin = set()
    for row in range(len(marks)):
        for col in range(len(marks[0])):
            if left < col < right and up < row < down:
                marks[row][col] = obj_mark
            elif (col == left or col == right) and up <= row <= down:
                marks[row][col] = lin_mark
                lin.add((row, col))
            elif (row == up or row == down) and left <= col <= right:
                marks[row][col] = lin_mark
                lin.add((row, col))
            elif (row == up - 1 or row == down + 1) and left <= col <= right:
                marks[row][col] = lout_mark
                lout.add((row, col))
            elif (col == left - 1 or col == right + 1) and up <= row <= down:
                marks[row][col] = lout_mark
                lout.add((row, col))
            else:
                marks[row][col] = bg_mark
    return marks, lin, lout


def expand_curve(img, avg_obj_color, epsilon, marks, lout, lin, lin_mark, lout_mark, bg_mark):
    aux_lout = list(lout)
    for pixel in aux_lout:
        if fd(img[pixel[0]][pixel[1]], avg_obj_color, epsilon) > 0:
            lout.remove(tuple(pixel))
            lin.add(tuple(pixel))
            marks[pixel[0]][pixel[1]] = lin_mark
            if pixel[0] + 1 < len(marks):
                if marks[pixel[0] + 1][pixel[1]] == bg_mark:
                    marks[pixel[0] + 1][pixel[1]] = lout_mark
                    lout.add((pixel[0] + 1, pixel[1]))
            if pixel[0] - 1 >= 0:
                if marks[pixel[0] - 1][pixel[1]] == bg_mark:
                    marks[pixel[0] - 1][pixel[1]] = lout_mark
                    lout.add((pixel[0] - 1, pixel[1]))
            if pixel[1] + 1 < len(marks[0]):
                if marks[pixel[0]][pixel[1] + 1] == bg_mark:
                    marks[pixel[0]][pixel[1] + 1] = lout_mark
                    lout.add((pixel[0], pixel[1] + 1))
            if pixel[1] - 1 >= 0:
                if marks[pixel[0]][pixel[1] - 1] == bg_mark:
                    marks[pixel[0]][pixel[1] - 1] = lout_mark
                    lout.add((pixel[0], pixel[1] - 1))


def contract_curve(img, avg_obj_color, epsilon, marks, lout, lin, lin_mark, lout_mark, obj_mark):
    aux_lin = list(lin)
    for pixel in aux_lin:
        if fd(img[pixel[0]][pixel[1]], avg_obj_color, epsilon) < 0:
            lin.remove(tuple(pixel))
            lout.add(tuple(pixel))
            marks[pixel[0]][pixel[1]] = lout_mark
            if pixel[0] + 1 < len(marks):
                if marks[pixel[0] + 1][pixel[1]] == obj_mark:
                    marks[pixel[0] + 1][pixel[1]] = lin_mark
                    lin.add((pixel[0] + 1, pixel[1]))
            if pixel[0] - 1 >= 0:
                if marks[pixel[0] - 1][pixel[1]] == obj_mark:
                    marks[pixel[0] - 1][pixel[1]] = lin_mark
                    lin.add((pixel[0] - 1, pixel[1]))
            if pixel[1] + 1 < len(marks[0]):
                if marks[pixel[0]][pixel[1] + 1] == obj_mark:
                    marks[pixel[0]][pixel[1] + 1] = lin_mark
                    lin.add((pixel[0], pixel[1] + 1))
            if pixel[1] - 1 >= 0:
                if marks[pixel[0]][pixel[1] - 1] == obj_mark:
                    marks[pixel[0]][pixel[1] - 1] = lin_mark
                    lin.add((pixel[0], pixel[1] - 1))


def has_finished_active_contours(img, avg_obj_color, epsilon, lin, lout):
    for pixel in lin:
        if fd(img[pixel[0]][pixel[1]], avg_obj_color, epsilon) < 0:
            return False
    for pixel in lout:
        if fd(img[pixel[0]][pixel[1]], avg_obj_color, epsilon) > 0:
            return False
    return True


def hough_linear(img, epsilon, t1, t2, theta_step: int = 7, rho_step: int = 5):
    border_img = canny(img, t1, t2)
    d = np.max([img.shape[0], img.shape[1]])
    rho = math.sqrt(2) * d

    rho_range = np.arange(-rho, rho, rho_step)
    theta_range = np.deg2rad(np.arange(-90, 90, theta_step))

    # Puntos de borde: x es la columna, y es la fila
    rows, cols = np.asarray(border_img == 255).nonzero()
    accumulator = np.zeros((len(theta_range), len(rho_range)))
    for theta_idx, theta in enumerate(theta_range):
        # Veo que puntos cumplen la ecuacion de la recta rho = x cos(theta) + y sin(theta)
        point_rho = cols * np.cos(theta) + rows * np.sin(theta)
        accumulator[theta_idx] = np.sum(np.abs(rho_range[np.newaxis, :] - point_rho[:, np.newaxis]) < epsilon, axis=0)

    result = to_rgb(img)
    max_votes = np.max(accumulator)
    if max_votes == 0:
        return result
    for rho_idx in range(len(rho_range)):
        for theta_idx in range(len(theta_range)):
            if accumulator[theta_idx, rho_idx] >= 0.8 * max_votes:
                result = draw_lines(result, rho_range[rho_idx], theta_range[theta_idx])
    return result


def draw_lines(img, rho, theta):
    # Dos puntos de la recta x cos(theta) + y sin(theta) = rho, bien afuera de la imagen; PIL recorta la linea
    a, b = np.cos(theta), np.sin(theta)
    x0, y0 = a * rho, b * rho
    length = img.shape[0] + img.shape[1]
    start = (x0 - length * b, y0 + length * a)
    end = (x0 + length * b, y0 - length * a)
    aux_img = Image.fromarray(img)
    ImageDraw.Draw(aux_img).line([start, end], fill='red')
    return np.array(aux_img)
