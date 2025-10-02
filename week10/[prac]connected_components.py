import numpy as np
import cv2
from collections import deque
def labeling(B, neighbor):
    label_image = np.zeros(B.shape)
    num_features = 1
    row_size, col_size = B.shape

    B = np.where(B == 255, -1, 0)
    object_cells = np.where(B == -1)
    object_y_list = object_cells[0]
    object_x_list = object_cells[1]

    dy = [-1, -1, -1, 0, 1, 1, 1, 0]
    dx = [-1, 0, 1, 1, 1, 0, -1, -1]

    connect = []
    visited = np.zeros(B.shape)

    for neighbor_idx in range(len(object_y_list)):
        neighbor_y = object_y_list[neighbor_idx]
        neighbor_x = object_x_list[neighbor_idx]

        if visited[neighbor_y][neighbor_x]:
            continue

        dq = deque([(neighbor_y, neighbor_x)])
        visited[neighbor_y][neighbor_x] = 1
        connect.append((neighbor_y, neighbor_x))

        while dq:
            y, x = dq.popleft()

            for i in range(8):
                ny = y + dy[i]
                nx = x + dx[i]

                if not (0 <= ny < row_size and 0 <= nx < col_size):
                    continue

                if B[ny][nx] == -1 and not visited[ny][nx]:
                    visited[ny][nx] = 1
                    connect.append((ny, nx))
                    dq.append((ny, nx))

        for i in range(len(connect)):
            y, x = connect[i]
            label_image[y][x] = num_features

        connect.clear()
        num_features += 1

    return label_image, num_features

def main():
    example_2D = np.array([
        [1, 0, 1, 0, 0, 1, 0, 0, 1, 0],
        [1, 0, 1, 0, 0, 1, 0, 0, 1, 0],
        [1, 0, 1, 0, 0, 1, 0, 0, 1, 0],
        [1, 0, 1, 1, 1, 1, 0, 0, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 1, 0, 0, 1, 1, 1],
        [1, 1, 1, 0, 1, 0, 0, 1, 1, 1]
    ], np.uint8)

    label_image, num_features = labeling(example_2D * 255, neighbor=8)
    print(label_image)

if __name__ == '__main__':
    main()