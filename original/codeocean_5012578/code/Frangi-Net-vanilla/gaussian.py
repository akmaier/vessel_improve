import numpy as np
import scipy.ndimage as ndi
from itertools import combinations_with_replacement


class gaussian_generator():
    def __init__(self, sigma):
        self.sigma = sigma
        self.size = int(sigma * 6 + 1)
        if self.size % 2 == 0:
            self.size += 1
        self.x = np.zeros((self.size, self.size))
        self.x[int((self.size - 1) / 2), int((self.size - 1) / 2)] = 1

    def gaussian(self):
        return ndi.gaussian_filter(input=self.x, sigma=self.sigma)

    def gaussian_2nd_partial(self):
        img = np.zeros(shape=(self.size, self.size), dtype=np.float32)
        miu = int((self.size - 1) / 2)
        img[miu, miu] = 1
        axes = range(img.ndim)
        gf = ndi.gaussian_filter(img, self.sigma, mode='constant')
        gradients = np.gradient(gf)
        xx, xy, yy = [np.gradient(gradients[ax0], axis=ax1)
                   for ax0, ax1 in combinations_with_replacement(axes, 2)]

        return xx, xy, yy

