import sys

import numpy as np
import cv2
import time
from numba import jit

@jit(nopython=True)
def convert_uint8(src):
    return np.round((((src - src.min()) / (src.max() - src.min())) * 255)).astype(np.uint8)

@jit(nopython=True)
def my_padding(src, pad_shape, pad_type='zero'):
    (h, w) = src.shape
    (p_h, p_w) = pad_shape
    pad_img = np.zeros((h + 2 * p_h, w + 2 * p_w), dtype=np.float32)
    pad_img[p_h:p_h + h, p_w:p_w + w] = src

    if pad_type == 'repetition':
        print('repetition padding')
        # up
        pad_img[:p_h, p_w:p_w + w] = src[0, :]
        # down
        pad_img[p_h + h:, p_w:p_w + w] = src[h - 1, :]
        # left
        pad_img[:, :p_w] = pad_img[:, p_w:p_w + 1]
        # right
        pad_img[:, p_w + w:] = pad_img[:, p_w + w - 1: p_w + w]
    return pad_img

@jit(nopython=True)
def my_normalize(src):
    dst = src.copy()
    dst *= 255
    dst = np.clip(dst, 0, 255)
    return dst.astype(np.uint8)

@jit(nopython=True)
def add_gaus_noise(src, mean=0, sigma=0.1):
    dst = src / 255
    h, w = dst.shape
    noise = np.random.normal(mean, sigma, size=(h, w))
    dst += noise
    return dst

@jit(nopython=True)
def cal_bilateral_filter(pad_src, row, col, f_row, f_col, fsize, bsize, sigma_xy, sigma_r):
    bilateral_filter = np.zeros((bsize, bsize), dtype=np.float64)

    for filter_row in range(fsize):
        for filter_col in range(fsize):
            filter_img_row = f_row + filter_row
            filter_img_col = f_col + filter_col
            bilateral_filter[filter_row][filter_col] = np.exp(
                -1 * ((row - filter_img_row) ** 2 + (col - filter_img_col) ** 2) / (2 * (sigma_xy ** 2)))
            bilateral_filter[filter_row][filter_col] *= np.exp(
                -1 * ((pad_src[row][col] - pad_src[filter_img_row][filter_img_col]) ** 2) / (2 * (sigma_r ** 2)))

    return bilateral_filter

@jit(nopython=True)
def my_bilateral_with_patch(src, fsize, bsize, sigma_xy, sigma_r, pad_type='zero'):
    (h, w) = src.shape
    pad_size = bsize // 2
    pad_src = my_padding(src, (pad_size, pad_size), pad_type)

    dst = np.zeros((h,w), dtype=np.float64)

    for i in range(h):
        # print('\r%d / %d ...' %(i, h), end="")
        for j in range(w):
            row = i + pad_size
            col = j + pad_size

            # 본인 패치에 대한 bilateral filter
            main_bilateral_filter = cal_bilateral_filter(pad_src, row, col, row - (fsize // 2), col - (fsize // 2), fsize, bsize, sigma_xy, sigma_r)

            SSD = sys.maxsize
            adj_start = (0, 0)

            # box 영역 내의 유사 인접 패치 구하기
            for box_offset_row in range(bsize - fsize + 1):
                for box_offset_col in range(bsize - fsize + 1):
                    adj_start_row = row - (bsize // 2) + box_offset_row
                    adj_start_col = col - (bsize // 2) + box_offset_col

                    if adj_start_row + (fsize // 2) == row and adj_start_col + (fsize // 2) == col:
                        continue

                    SSD_tmp = 0

                    for patch_row in range(fsize):
                        for patch_col in range(fsize):
                            adj_row = adj_start_row + patch_row
                            adj_col = adj_start_col + patch_col
                            origin_row = row - (fsize // 2) + patch_row
                            origin_col = col - (fsize // 2) + patch_col

                            SSD_tmp += (pad_src[adj_row][adj_col] - pad_src[origin_row][origin_col]) ** 2

                    if SSD_tmp < SSD:
                        SSD = SSD_tmp
                        adj_start = (adj_start_row, adj_start_col)

            # 유사 인접 패치의 bilateral filter 구하기
            adj_bilateral_filter = cal_bilateral_filter(pad_src, row, col, adj_start[0], adj_start[1], fsize, bsize, sigma_xy, sigma_r)

            # 필터의 총합이 1이 되도록 보정해주기
            N = np.sum(main_bilateral_filter + adj_bilateral_filter)
            main_bilateral_filter /= N
            adj_bilateral_filter /= N

            # dst 구하기
            for main_row in range(fsize):
                for main_col in range(fsize):
                    pad_src_row = row - (fsize // 2) + main_row
                    pad_src_col = col - (fsize // 2) + main_col
                    pad_adj_row = adj_start[0] + main_row
                    pad_adj_col = adj_start[1] + main_col
                    dst[i][j] += main_bilateral_filter[main_row][main_col] * pad_src[pad_src_row][pad_src_col]
                    dst[i][j] += adj_bilateral_filter[main_row][main_col] * pad_src[pad_adj_row][pad_adj_col]

    return my_normalize(dst)

if __name__ == '__main__':

    src = cv2.imread('baby.png', cv2.IMREAD_GRAYSCALE)
    np.random.seed(seed=100)

    src_noise = add_gaus_noise(src, mean=0, sigma=0.1)
    start = time.time()
    dst = my_bilateral_with_patch(src_noise, 11, 17, sigma_xy=5, sigma_r=0.2)
    print('\n', time.time() - start)
    cv2.imshow('src', src)
    cv2.imshow('src_noise', my_normalize(src_noise))
    cv2.imshow('dst', dst)
    cv2.waitKey()
    cv2.destroyAllWindows()
