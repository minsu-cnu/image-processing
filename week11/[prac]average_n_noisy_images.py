import cv2
import numpy as np

def add_gaus_noise(src, mean=0, sigma=0.1):
    # np.random.normal(mean, sigma, size=(h, w)) 사용
    h, w = src.shape
    gaus_noise = np.random.normal(mean, sigma, size=(h, w))

    dst = (src / 255) + gaus_noise

    return dst * 255


def main():
    np.random.seed(seed=100)

    src = cv2.imread("Lena.png", cv2.IMREAD_GRAYSCALE)
    N = 100
    h, w = src.shape
    N_imgs = np.zeros((N, h, w), dtype=np.float64)

    for i in range(N):
        N_imgs[i] = add_gaus_noise(src)

    dst = np.mean(N_imgs, axis=0)
    dst = np.clip(dst+0.5, 0, 255)
    dst = dst.astype(np.uint8)

    noisy_image = N_imgs[-1]
    noisy_image = np.clip(noisy_image+0.5, 0, 255)
    noisy_image = noisy_image.astype(np.uint8)

    cv2.imshow('original', src)
    cv2.imshow('noisy image', noisy_image)
    cv2.imshow('noise removal', dst)
    cv2.waitKey()
    cv2.destroyAllWindows()

    return

if __name__ == '__main__':
    main()

