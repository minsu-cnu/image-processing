import numpy as np
import cv2
import time

def my_median_filtering(src, fsize):
    # np.median() 사용 가능

    dst = np.zeros(src.shape, dtype=np.float32)
    row_size, col_size = dst.shape

    half = fsize // 2

    for row in range(row_size):
        for col in range(col_size):
            candidate = []
            for f_row in range(-half, half+1):
                for f_col in range(-half, half+1):
                    nrow = row + f_row
                    ncol = col + f_col
                    if not ((0 <= nrow < row_size) and (0 <= ncol < col_size)):
                        continue

                    candidate.append(src[nrow][ncol])

            candidate.sort()
            candidate_cnt = len(candidate)

            if len(candidate) % 2 != 0:
                dst[row][col] = candidate[candidate_cnt//2]
            else:
                dst[row][col] = (candidate[candidate_cnt//2] + candidate[(candidate_cnt//2)-1]) / 2

    return dst.astype(np.uint8)

def add_snp_noise(src, prob):

    h, w = src.shape

    # np.random.rand = 0 ~ 1 사이의 값이 나옴
    noise_prob = np.random.rand(h, w)
    dst = np.zeros((h, w), dtype=np.uint8)

    for row in range(h):
        for col in range(w):
            if noise_prob[row, col] < prob:
                # pepper noise
                dst[row, col] = 0
            elif noise_prob[row, col] > 1 - prob:
                # salt noise
                dst[row, col] = 255
            else:
                dst[row, col] = src[row, col]

    return dst

def add_padding(src, pad_size, pad_type='zeros'):
    (h, w) = src.shape
    p_h, p_w = pad_size
    pad_img = np.zeros((h + p_h * 2, w + p_w * 2), dtype=np.uint8)
    pad_img[p_h:h + p_h, p_w:w + p_w] = src

    if pad_type == 'repetition':
        #up
        pad_img[:p_h, p_w:p_w + w] = src[0, :]
        #down
        pad_img[p_h + h:, p_w:p_w + w] = src[h-1, :]
        #left
        pad_img[:, :p_w] = pad_img[:, p_w:p_w + 1]
        #right
        pad_img[:, p_w + w:] = pad_img[:, p_w + w - 1:p_w + w]

    return pad_img

def avg_filtering(src, kernel, pad_type='zeros'):
    (h, w) = src.shape
    (k_h, k_w) = kernel.shape

    # 직접 구현한 my_padding 함수를 이용
    img_pad = add_padding(src, ((k_h - 1) // 2, (k_w - 1) // 2), pad_type)

    dst = np.zeros((h, w), dtype=np.float32)
    time_start = time.time()

    # filtering 진행하는 반복문 구현
    for row in range(h):
        for col in range(w):
            new_value = 0
            for row_kernel in range(k_h):
                for col_kernel in range(k_w):
                    new_value += img_pad[row + row_kernel][col + col_kernel] * kernel[row_kernel][col_kernel]

            new_value = round(new_value)
            dst[row][col] = new_value

    dst = np.clip(dst, 0, 255).astype(np.uint8)  # float -> uint8 변환

    return dst


def main():
    np.random.seed(seed=100)
    src = cv2.imread("Lena.png", cv2.IMREAD_GRAYSCALE)

    # 원본 이미지에 노이즈를 추가
    src_snp_noise = add_snp_noise(src, prob=0.05)

    # nxn average filter
    filter_size = 5
    avg_filter = np.ones((filter_size, filter_size))
    avg_filter /= np.sum(avg_filter)

    # 평균 필터 적용
    average_start_time = time.time()
    dst_avg =avg_filtering(src_snp_noise, avg_filter)
    dst_avg = dst_avg.astype(np.uint8)
    print('average filtering time : ', time.time() - average_start_time)

    # median filter 적용
    median_start_time = time.time()
    dst_median = my_median_filtering(src_snp_noise, filter_size)
    print('median filtering time : ', time.time() - median_start_time)

    cv2.imshow('original', src)
    cv2.imshow('Salt and pepper noise', src_snp_noise)
    cv2.imshow('noise removal(average fileter)', dst_avg)
    cv2.imshow('noise removal(median filter)', dst_median)
    cv2.waitKey()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
