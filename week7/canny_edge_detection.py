from collections import deque

import cv2
import numpy as np


def min_max_scaling(src):
    return 255 * ((src - src.min()) / (src.max() - src.min()))


def get_DoG_filter(fsize, sigma):
    DoG_x = np.zeros((fsize, fsize), np.float64)
    DoG_y = np.zeros((fsize, fsize), np.float64)
    half = fsize // 2
    for y in range(-half, half + 1):
        for x in range(-half, half + 1):
            DoG_x[y + half, x + half] = (-x / (2 * np.pi * sigma ** 4)) * np.exp(
                -((x ** 2 + y ** 2) / (2 * sigma ** 2)))
            DoG_y[y + half, x + half] = (-y / (2 * np.pi * sigma ** 4)) * np.exp(
                -((x ** 2 + y ** 2) / (2 * sigma ** 2)))

    return DoG_x, DoG_y


def calculate_magnitude(gradient_x, gradient_y):
    magnitude = np.sqrt(gradient_x ** 2 + gradient_y ** 2)
    return magnitude


def non_maximum_suppression(gradient_x, gradient_y, magnitude, n):
    row_size, col_size = magnitude.shape
    large_magnitude = magnitude.copy()

    for row in range(row_size):
        for col in range(col_size):
            a = gradient_y[row][col] / gradient_x[row][col] if gradient_x[row][col] != 0 else 0

            for i in range(-(n//2), (n//2)+1):
                if i == 0:
                    continue

                if gradient_x[row][col] == 0:
                    x = col
                    y = row + i
                    if not (0 <= y < row_size):
                        continue
                    large_magnitude[row][col] = max(large_magnitude[row][col], magnitude[y][x])
                elif abs(a) < 1:
                    x = col + i
                    y = row + (a * i)
                    if not (0 <= x < col_size and 0 <= y <= row_size-1):
                        continue

                    y_floor = int(np.floor(y))
                    y_ceil = int(np.ceil(y))
                    if not (0 <= y_floor < row_size and 0 <= y_ceil < row_size):
                        continue

                    if y_floor == y_ceil:
                        large_magnitude[row][col] = max(large_magnitude[row][col], magnitude[int(y)][x])
                    else:
                        large_magnitude[row][col] = max(large_magnitude[row][col], magnitude[y_ceil][x] * (y - y_floor) + magnitude[y_floor][x] * (y_ceil - y))
                elif abs(a) >= 1:
                    x = col + (i / a)
                    y = row + i
                    if not (0 <= x <= col_size-1 and 0 <= y < row_size):
                        continue

                    x_floor = int(np.floor(x))
                    x_ceil = int(np.ceil(x))
                    if not (0 <= x_floor < col_size and 0 <= x_ceil < col_size):
                        continue

                    if x_floor == x_ceil:
                        large_magnitude[row][col] = max(large_magnitude[row][col], magnitude[y][int(x)])
                    else:
                        large_magnitude[row][col] = max(large_magnitude[row][col], magnitude[y][x_ceil] * (x - x_floor) + magnitude[y][x_floor] * (x_ceil - x))

            if large_magnitude[row][col] != magnitude[row][col]:
                large_magnitude[row][col] = 0

    return large_magnitude


def double_thresholding(nms_result, high_threshold, low_threshold):
    row_size, col_size = nms_result.shape
    thresholding_result = np.zeros(nms_result.shape)

    for row in range(row_size):
        for col in range(col_size):
            if nms_result[row][col] > high_threshold:
                thresholding_result[row][col] = 255
            elif nms_result[row][col] < low_threshold:
                thresholding_result[row][col] = 0
            else:
                thresholding_result[row][col] = 128

    return thresholding_result


def determine_edge(thresholding_result):
    row_size, col_size = thresholding_result.shape
    canny_edge_result = thresholding_result.copy()
    weak_edges = np.where(thresholding_result == 128)
    weak_edges_y = weak_edges[0]
    weak_edges_x = weak_edges[1]
    connect = []

    visited = np.zeros(canny_edge_result.shape)

    dy = [-1, -1, -1, 0, 1, 1, 1, 0]
    dx = [-1, 0, 1, 1, 1, 0, -1, -1]

    for weak_idx in range(len(weak_edges_y)):
        weak_y = weak_edges_y[weak_idx]
        weak_x = weak_edges_x[weak_idx]

        if visited[weak_y][weak_x]:
            continue

        dq = deque([(weak_y, weak_x)])
        visited[weak_y][weak_x] = 1
        connect.append((weak_y, weak_x))
        is_connected = False

        while dq:
            y, x = dq.popleft()

            for i in range(8):
                ny = y + dy[i]
                nx = x + dx[i]

                if not (0 <= ny < row_size and 0 <= nx < col_size):
                    continue

                if canny_edge_result[ny][nx] == 255:
                    is_connected = True
                    break
                elif canny_edge_result[ny][nx] == 128 and not visited[ny][nx]:
                    visited[ny][nx] = 1
                    connect.append((ny, nx))
                    dq.append((ny, nx))

            if is_connected:
                break

        for i in range(len(connect)):
            y, x = connect[i]

            if is_connected:
                canny_edge_result[y][x] = 255
            else:
                canny_edge_result[y][x] = 0

        connect.clear()

    return canny_edge_result


def main():
    image = cv2.imread('noise_Lena.png', cv2.IMREAD_GRAYSCALE).astype(np.float32)

    DoG_x, DoG_y = get_DoG_filter(fsize=5, sigma=1)
    gradient_y = cv2.filter2D(image, -1, DoG_y)
    gradient_x = cv2.filter2D(image, -1, DoG_x)
    magnitude = calculate_magnitude(gradient_x=gradient_x, gradient_y=gradient_y)
    nms_result = non_maximum_suppression(gradient_x=gradient_x, gradient_y=gradient_y, magnitude=magnitude, n=5)
    thresholding_result = double_thresholding(nms_result=nms_result, high_threshold=10, low_threshold=4)
    canny_edge_result = determine_edge(thresholding_result=thresholding_result)

    cv2.imwrite('magnitude.png', min_max_scaling(magnitude))
    cv2.imwrite('nms.png', min_max_scaling(nms_result))
    cv2.imwrite('thresholding.png', thresholding_result)
    cv2.imwrite('canny_edge.png', canny_edge_result)


if __name__ == '__main__':
    main()