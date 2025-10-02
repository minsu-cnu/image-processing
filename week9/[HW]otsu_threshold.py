import math

import cv2
import numpy as np

def otsu_method_by_inter_class_variance(src, mask):
    src_masked_size = len(mask[mask==255])
    p = np.zeros(256)

    for i in range(256):
        p[i] = len(src[(src == i) & (mask == 255)]) / src_masked_size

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

    fat = np.zeros(src.shape)
    fat[src > k] = 255
    fat[mask == 0] = 0
    fat_ratio = len(fat[fat == 255]) / len(mask[mask == 255])
    print(f'등심 영역중 지방의 비율: {fat_ratio}')

    return k, fat


def main():
    meat = cv2.imread("meat.png")
    src = cv2.imread("meat.png", cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread("mask.png", cv2.IMREAD_GRAYSCALE)

    # otsu's method 적용
    k, fat = otsu_method_by_inter_class_variance(src, mask)
    print(f'threshold: {k}')

    fat_3ch = np.zeros((fat.shape[0], fat.shape[1], 3), dtype=np.uint8)
    fat_3ch[:, :, 1] = fat

    # 원본 이미지에 dst 적용하기
    final = cv2.addWeighted(meat, 1, fat_3ch, 0.5, 0)

    cv2.imshow('meat', meat)
    cv2.imshow('fat_area', fat)
    cv2.imshow('fat_area_3ch', fat_3ch)
    cv2.imshow('final', final)
    cv2.waitKey()
    cv2.destroyAllWindows()

    # 보고서 첨부용
    cv2.imwrite('fat_area.png', fat)
    cv2.imwrite('final.png', final)

    return


if __name__ == '__main__':
    main()