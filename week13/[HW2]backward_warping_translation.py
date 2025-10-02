import cv2
import numpy as np
import matplotlib.pyplot as plt

def plot_out_list(output_list=[], titles=[], figsize=(10, 10)):
  plt.rcParams['figure.figsize'] = figsize
  row = 1
  col = len(output_list)

  for i in range(len(output_list)):
    image_index = i + 1
    plt.subplot(row, col, image_index)
    plt.imshow(output_list[i], cmap='gray', vmin=0, vmax=255)
    plt.title(titles[i])

  plt.show()
def backward_fit(src, matrix):
    h, w  = src.shape
    src = src.astype(np.float32)
    M_inv = np.linalg.inv(matrix)

    x1_new, y1_new, _ = np.dot(matrix, np.array([0, 0, 1]))
    x2_new, y2_new, _ = np.dot(matrix, np.array([w - 1, 0, 1]))
    x3_new, y3_new, _ = np.dot(matrix, np.array([0, h - 1, 1]))
    x4_new, y4_new, _ = np.dot(matrix, np.array([w - 1, h - 1, 1]))

    y_max = max(0, h - 1, y1_new, y3_new)
    y_min = min(0, h - 1, y1_new, y3_new)
    x_max = max(0, w - 1, x1_new, x2_new)
    x_min = min(0, w - 1, x1_new, x2_new)

    h_new = round(y_max - y_min)
    w_new = round(x_max - x_min)

    dst = np.zeros((h_new, w_new), dtype=np.float32)

    y_mediate = int(abs(y1_new)) if y1_new < 0 else 0
    x_mediate = int(abs(x1_new)) if x1_new < 0 else 0

    for row_new in range(int(y1_new), int(y3_new) + 1):
        for col_new in range(int(x1_new), int(x2_new) + 1):
            row_mediate = row_new + y_mediate
            col_mediate = col_new + x_mediate

            if not ((0 <= row_mediate < h_new) and (0 <= col_mediate < w_new)):
                continue

            cdn_new = np.array([col_new, row_new, 1])
            col_old, row_old, _ = np.dot(M_inv, cdn_new)
            col_old = int(col_old)
            row_old = int(row_old)

            if not ((0 <= row_old < h) and (0 <= col_old < w)):
                continue

            dst[row_mediate][col_mediate] = src[row_old][col_old]

    dst = np.clip(np.round(dst), 0, 255).astype(np.uint8)

    return dst


if __name__ == '__main__':
    src = cv2.imread('Lena.png', cv2.IMREAD_GRAYSCALE)

    # translation
    M1 = np.array([[1, 0, 500], [0, 1, 600], [0, 0, 1]])
    M2 = np.array([[1, 0, -500], [0, 1, 600], [0, 0, 1]])
    M3 = np.array([[1, 0, 500], [0, 1, -600], [0, 0, 1]])
    M4 = np.array([[1, 0, -500], [0, 1, -600], [0, 0, 1]])

    final1 = backward_fit(src, M1)
    final2 = backward_fit(src, M2)
    final3 = backward_fit(src, M3)
    final4 = backward_fit(src, M4)

    plot_out_list([src, final1, final2, final3, final4], ['Original', 'final1', 'final2', 'final3', 'final4'], figsize=(15, 15))

    cv2.waitKey()
    cv2.destroyAllWindows()