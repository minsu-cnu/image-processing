import cv2
import numpy as np

src = cv2.imread('Lena.png', cv2.IMREAD_GRAYSCALE)

# kernel1 = np.zeros((3, 3))
# kernel1[1][1] = 2
# dst1 = cv2.filter2D(src, cv2.CV_32F, kernel1, borderType=cv2.BORDER_REPLICATE)
#
# kernel2 = np.ones((3, 3))
# kernel2 /= np.sum(kernel2)
# dst2 = cv2.filter2D(src, cv2.CV_32F, kernel2, borderType=cv2.BORDER_REPLICATE)
#
# dst3 = dst1 - dst2
# dst3 = (np.clip(dst3 + 0.5, 0, 255)).astype(np.uint8)

kernel1 = np.zeros((3, 3))
kernel1[1][1] = 2

kernel2 = np.ones((3, 3))
kernel2 /= np.sum(kernel2)

kernel3 = kernel1 - kernel2

dst = cv2.filter2D(src, cv2.CV_32F, kernel3, borderType=cv2.BORDER_REPLICATE)
dst = (np.clip(dst + 0.5, 0, 255)).astype(np.uint8)

cv2.imshow('original', src)
# cv2.imshow('dst1', dst1)
# cv2.imshow('dst2', dst2)
# cv2.imshow('dst3', dst3)

cv2.imshow('dst', dst)

cv2.waitKey()
cv2.destroyAllWindows()