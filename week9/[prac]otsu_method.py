import math

import cv2
import numpy as np

def otsu_method_by_inter_class_variance(src):
    p = np.zeros(256)
    src_size = (src.shape[0] * src.shape[1])

    for i in range(256):
        p[i] = len(src[src == i]) / src_size

    result = 0
    cur_var = 0

    for k in range(256):
        q1 = sum(p[:k+1])
        if q1 == 0:
            continue

        m1 = 0
        for i in range(k+1):
            m1 += p[i] * i

        m1 /= q1

        q2 = sum(p[k+1:])
        if q2 == 0:
            continue

        m2 = 0
        for i in range(k+1, 256):
            m2 += p[i] * i

        m2 /= q2

        var = q1 * q2 * math.pow(m1 - m2, 2)

        if var > cur_var:
            cur_var = var
            result = k

    k = result
    print(k)

    fat = np.zeros(src.shape)
    fat[src > k] = 255

    return k, fat


def main():

    src = cv2.imread("meat.png", cv2.IMREAD_GRAYSCALE)
    src_color = cv2.imread("meat.png", cv2.IMREAD_COLOR)

    k, fat = otsu_method_by_inter_class_variance(src)

    h, w = fat.shape
    fat_3ch = np.zeros((h, w, 3), dtype=np.uint8)
    fat_3ch[:, :, 1] = fat

    final_color = cv2.addWeighted(src_color, 1, fat_3ch, 0.5, 0)

    cv2.imshow('src', src)
    cv2.imshow('src_color', src_color)
    cv2.imshow('fat', fat)
    cv2.imshow('fat_3ch ', fat_3ch)
    cv2.imshow('final_color', final_color)

    cv2.waitKey()
    cv2.destroyAllWindows()

    return


if __name__ == '__main__':
    main()