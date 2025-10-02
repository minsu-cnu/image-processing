import math

import cv2
import numpy as np

def match_up_coordinates(old_shape, new_shape):
    old_h, old_w = old_shape
    new_h, new_w = new_shape
    a_y = (old_h - 1) / (new_h - 1)
    a_x = (old_w - 1) / (new_w - 1)
    b_y = 0.0
    b_x = 0.0
    return a_y, a_x, b_y, b_x

def bilinear_interpolation(y, x, old_src):
    old_h, old_w = old_src.shape
    y_floor = math.floor(y)
    x_floor = math.floor(x)
    y_ceil = math.ceil(y)
    x_ceil = math.ceil(x)

    intensity = (old_src[y_floor, x_floor] * (y_ceil - y) * (x_ceil - x) +
                 old_src[y_floor, min(old_w - 1, x_ceil)] * (y_ceil - y) * (x - x_floor) +
                 old_src[min(old_h - 1, y_ceil), x_floor] * (y - y_floor) * (x_ceil - x) +
                 old_src[min(old_h - 1, y_ceil), min(old_w - 1, x_ceil)] * (y - y_floor) * (x - x_floor))

    return intensity

def backward_fit(src, matrix):
    h, w = src.shape
    src = src.astype(np.float32)
    # matrix 역행렬 구하기
    M_inv = np.linalg.inv(matrix)

    x1_new, y1_new, _ = np.dot(M, np.array([0, 0, 1]))
    x2_new, y2_new, _ = np.dot(M, np.array([w - 1, 0, 1]))
    x3_new, y3_new, _ = np.dot(M, np.array([0, h - 1, 1]))
    x4_new, y4_new, _ = np.dot(M, np.array([w - 1, h - 1, 1]))

    y_new_max = max(y1_new, y2_new, y3_new, y4_new)
    y_new_min = min(y1_new, y2_new, y3_new, y4_new)
    x_new_max = max(x1_new, x2_new, x3_new, x4_new)
    x_new_min = min(x1_new, x2_new, x3_new, x4_new)

    h_new = round(y_new_max - y_new_min)
    w_new = round(x_new_max - x_new_min)

    dst = np.zeros((h_new, w_new), dtype=np.float32)

    w_diff = round(abs(x1_new - x3_new))

    for row_new in range(h_new):
        for col_new in range(w_new):
            cdn_new = np.array([col_new - w_diff, row_new, 1])
            col_old, row_old, _ = np.dot(M_inv, cdn_new)
            if not ((0 <= row_old < h) and (0 <= col_old < w)):
                continue
            dst[row_new][col_new] = bilinear_interpolation(row_old, col_old, src)

    dst = np.clip(np.round(dst), 0 , 255).astype(np.uint8)

    return dst

if __name__ == '__main__':
    src = cv2.imread("Lena.png", cv2.IMREAD_GRAYSCALE)

    # Rotation 20 -> shearing -> scaling
    radian = np.deg2rad(20)
    M_ro = np.array([[np.cos(radian), -np.sin(radian), 0], [np.sin(radian), np.cos(radian), 0], [0, 0, 1]])
    M_sh = np.array([[1, 0.2, 0], [0, 1, 0], [0, 0, 1]])
    M_sc = np.array([[1.2, 0, 0], [0, 1.2, 0], [0, 0, 1]])
    M = np.dot(np.dot(M_sc, M_sh), M_ro)

    final = backward_fit(src, M)

    cv2.imshow('lena_gray', src)
    cv2.imshow('final', final)
    cv2.imwrite('[HW1]final.png', final)

    cv2.waitKey()
    cv2.destroyAllWindows()
