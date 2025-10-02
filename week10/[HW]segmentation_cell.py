import math

import cv2
import numpy as np
from collections import deque


def get_hist(src):
    hist = np.zeros(256)

    for i in range(256):
        hist[i] = len(src[src == i])

    return hist

def otsu_method(src):
    src_size = (src.shape[0] * src.shape[1])
    p = get_hist(src) / src_size

    result = 0
    cur_var = 0
    prev_q1 = p[0]
    prev_q2 = sum(p[1:])
    prev_m1 = 0
    prev_m2 = 0

    if prev_q2 != 0:
        for i in range(1, 256):
            prev_m2 += i * p[i]

        prev_m2 /= prev_q2
    else:
        prev_m2 = 0

    for k in range(1, 256):
        q1 = prev_q1 + p[k]
        q2 = prev_q2 - p[k]

        m1 = prev_q1 * prev_m1 + k * p[k]

        if q1 == 0:
            m1 /= 1e-10
        else:
            m1 /= q1

        m2 = (1 - prev_q1) * prev_m2 - k * p[k]

        if q1 == 1:
            m2 /= 1e-10
        else:
            m2 /= (1 - q1)

        var = q1 * q2 * math.pow(m1 - m2, 2)

        if var > cur_var:
            cur_var = var
            result = k

        prev_q1 = q1
        prev_q2 = q2
        prev_m1 = m1
        prev_m2 = m2

    k = result

    threshold = np.zeros(src.shape)
    threshold[src < k] = 255

    return threshold

def dilation(B, S):
    row_size, col_size = B.shape
    dst = np.zeros(B.shape)
    dst[B == 255] = 255
    obj = np.where(dst == 255)
    obj_y_list = obj[0]
    obj_x_list = obj[1]
    half = S.shape[0] // 2

    for obj_idx in range(len(obj_y_list)):
        y = obj_y_list[obj_idx]
        x = obj_x_list[obj_idx]

        for s_y in range(-half, half+1):
            for s_x in range(-half, half+1):
                adj_y = y + s_y
                adj_x = x + s_x

                if not (0 <= adj_y < row_size and 0 <= adj_x < col_size):
                    continue

                dst[adj_y][adj_x] = 255

    return dst

def erosion(B, S):
    row_size, col_size = B.shape
    dst = np.zeros(B.shape)
    obj = np.where(B == 255)
    obj_y_list = obj[0]
    obj_x_list = obj[1]
    half = S.shape[0] // 2

    for obj_idx in range(len(obj_y_list)):
        y = obj_y_list[obj_idx]
        x = obj_x_list[obj_idx]

        is_selected = True

        for s_y in range(-half, half+1):
            for s_x in range(-half, half+1):
                adj_y = y + s_y
                adj_x = x + s_x

                if not (0 <= adj_y < row_size and 0 <= adj_x < col_size):
                    is_selected = False
                    continue

                if not B[adj_y][adj_x]:
                    is_selected = False

        dst[y][x] = 255 if is_selected else 0

    return dst

def opening(B, S):
    dst_erosion = erosion(B, S)
    dst = dilation(dst_erosion, S)

    return dst

def closing(B, S):
    dst_dilation = dilation(B, S)
    dst = erosion(dst_dilation, S)

    return dst

def main():
    original = cv2.imread('cell.png')
    gray_scale = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    # B_test = np.array(
    #     [[0, 0, 0, 0, 0, 0, 0, 0],
    #      [1, 1, 1, 1, 1, 1, 1, 0],
    #      [0, 0, 0, 1, 1, 1, 1, 0],
    #      [0, 0, 0, 1, 1, 1, 1, 0],
    #      [0, 0, 1, 1, 1, 1, 1, 0],
    #      [0, 0, 0, 1, 1, 1, 1, 0],
    #      [0, 0, 0, 0, 0, 0, 0, 0]])
    S = np.array(
        [[1, 1, 1],
         [1, 1, 1],
         [1, 1, 1]])

    # B_test *= 255
    mask = closing(opening(otsu_method(gray_scale), S), S)
    original[mask == 0] -= 127
    cv2.imwrite('result.png', original)

if __name__ == '__main__':
    main()
