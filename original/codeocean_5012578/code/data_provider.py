import numpy as np
import h5py
import os
from os import listdir
from random import shuffle


class Data_Provider():
    def __init__(self, num_class=1, num_channel=1):
        self.num_class = num_class
        self.num_channel = num_channel
        self.x_size = (584, 876)
        self.y_size = (2336, 3504)
        self.index = 0
        self.train_sets = None
        self.path = None

    def seperate_sets(self, path):
        self.path = path
        all_files = [f for f in listdir(self.path)]
        shuffle(all_files)
        self.valid_sets = all_files[: 8]
        self.train_sets = all_files[8: 23]
        self.test_sets = all_files[23:]
        print('valid sets:', end=' ')
        print(self.valid_sets)
        print('train sets:', end=' ')
        print(self.train_sets)
        print('test sets:', end=' ')
        print(self.test_sets)

    def restore_sets(self):
        self.train_sets = ['12_g.h5', '10_g.h5', '1_h.h5', '2_d.h5',
                           '2_h.h5', '10_d.h5', '11_d.h5', '4_d.h5',
                           '1_g.h5', '15_h.h5', '2_g.h5', '12_h.h5',
                           '3_d.h5', '8_g.h5', '3_g.h5']
        self.valid_sets = ['4_h.h5', '6_d.h5', '13_h.h5', '11_h.h5',
                           '9_h.h5', '6_g.h5', '7_d.h5', '5_d.h5']
        self.test_sets = ['11_g.h5', '3_h.h5', '9_g.h5', '15_d.h5',
                          '6_h.h5', '9_d.h5', '5_g.h5', '8_h.h5',
                          '10_h.h5', '13_d.h5', '1_d.h5', '14_d.h5',
                          '14_h.h5', '5_h.h5', '4_g.h5', '7_g.h5',
                          '14_g.h5', '15_g.h5', '12_d.h5', '8_d.h5',
                          '7_h.h5', '13_g.h5']

        print('valid sets:', end=' ')
        print(self.valid_sets)
        print('train sets:', end=' ')
        print(self.train_sets)
        print('test sets:', end=' ')
        print(self.test_sets)

    def check_train_dataset(self):
        file_name = self.train_sets[0]
        hf = h5py.File(os.path.join(self.path, file_name), 'r')
        x = hf['X']
        y = hf['Y']
        m = hf['M']
        w = hf['W']
        print('x dtype:', x.dtype)
        print('x shape:', end=' ')
        print(np.shape(x))
        print('x range:', str(np.min(x)) + ' to ' + str(np.max(x)))

        print('y dtype:', y.dtype)
        print('y shape:', end=' ')
        print(np.shape(y))
        print('y range:', str(np.min(y)) + ' to ' + str(np.max(y)))

        print('m dtype:', m.dtype)
        print('m shape:', end=' ')
        print(np.shape(m))

        print('w dtype:', w.dtype)
        print('w shape:', end=' ')
        print('w range:', str(np.min(w)) + ' to ' + str(np.max(w)))

        print(np.shape(w))

    def provide_valid_all(self):
        print('providing validation datasets!')
        x = np.zeros(shape=(len(self.valid_sets), self.x_size[0], self.x_size[1], self.num_channel), dtype=np.float32)
        y = np.zeros(shape=(len(self.valid_sets), self.y_size[0], self.y_size[1], self.num_class), dtype=np.float32)
        m = np.zeros(shape=(len(self.valid_sets), self.y_size[0], self.y_size[1], self.num_class), dtype=np.bool)
        w = np.zeros(shape=(len(self.valid_sets), self.y_size[0], self.y_size[1], self.num_class), dtype=np.float32)
        for i, file in enumerate(self.valid_sets):
            hf = h5py.File(os.path.join(self.path, file), 'r')
            x[i, :, :, 0:1] = hf.get('X').value.astype(np.float32)
            y[i, :, :, 1:] = hf.get('Y').value.astype(np.float32)
            y[i, :, :, 0:1] = 1 - y[i, :, :, 1:]
            m[i, :, :, 0:1] = hf.get('M').value.astype(np.bool)
            m[i, :, :, 1:] = m[i, :, :, 0:1]
            w[i, :, :, 0:1] = hf.get('W').value.astype(np.float32)
            w[i, :, :, 1:] = w[i, :, :, 0:1]
            hf.close()
        return x, y, m, w

    def provide_train(self, batch_size):
        x = np.zeros(shape=(batch_size, self.x_size[0], self.x_size[1], self.num_channel), dtype=np.float32)
        y = np.zeros(shape=(batch_size, self.y_size[0], self.y_size[1], self.num_class), dtype=np.float32)
        m = np.zeros(shape=(batch_size, self.y_size[0], self.y_size[1], self.num_class), dtype=np.bool)
        w = np.zeros(shape=(batch_size, self.y_size[0], self.y_size[1], self.num_class), dtype=np.float32)
        for i in range(batch_size):
            hf = h5py.File(os.path.join(self.path, self.train_sets[self.index]), 'r')
            x[i, :, :, 0: 1] = hf.get('X').value.astype(np.float32)
            y[i, :, :, 1:] = hf.get('Y').value.astype(np.float32)
            y[i, :, :, 0: 1] = 1 - y[i, :, :, 1:]
            m[i, :, :, 0: 1] = hf.get('M').value.astype(np.float32)
            m[i, :, :, 1:] = m[i, :, :, 0: 1]
            w[i, :, :, 0: 1] = hf.get('W').value.astype(np.float32)
            w[i, :, :, 1:] = w[i, :, :, 0: 1]

            if self.index < len(self.train_sets) - 1:
                self.index += 1
            else:
                shuffle(self.train_sets)
                self.index = 0
        return x, y, m, w

    def provide_test(self, file_path):
        hf = h5py.File(file_path, 'r')
        x = np.zeros(shape=(1, self.x_size[0], self.x_size[1], self.num_channel), dtype=np.float32)
        m = np.zeros(shape=(1, self.y_size[0], self.y_size[1], self.num_class), dtype=np.bool)
        x[0, :, :, 0: 1] = hf.get('X').value
        m[0, :, :, 0: 1] = hf.get('M').value
        m[0, :, :, 1:] = m[0, :, :, 0:1]
        return x, m


# def provide_augmented(self, batch_size):
#     index_set = np.random.randint(0, len(self.train_sets), batch_size)
#     x = np.zeros(shape=(batch_size, self.patch_size[0], self.patch_size[1], self.num_channel), dtype=np.float32)
#     y = np.zeros(shape=(batch_size, self.patch_size[0], self.patch_size[1], self.num_class), dtype=np.float32)
#     m = np.zeros(shape=(batch_size, self.patch_size[0], self.patch_size[1], self.num_class), dtype=np.float32)
#     w = np.zeros(shape=(batch_size, self.patch_size[0], self.patch_size[1], self.num_class), dtype=np.float32)
#     randState = None
#     for i, ind in enumerate(index_set):
#         hf = h5py.File(os.path.join(self.path + '/data_h5/', self.train_sets[ind]), 'r')
#         rand_ind = np.random.choice(hf['ML'].shape[0])
#         rand_y, rand_x = hf['ML'][rand_ind]
#
#         x[i, :, :, 0: 1] = hf['X'][0, rand_y-self.offset: rand_y+self.offset, rand_x-self.offset: rand_x+self.offset, 0: 1]
#         y[i, :, :, 0: 1] = 1 - hf['Y'][0, rand_y-self.offset: rand_y+self.offset, rand_x-self.offset: rand_x+self.offset, 0: 1]
#         m[i, :, :, 0: 1] = hf['M'][0, rand_y-self.offset: rand_y+self.offset, rand_x-self.offset: rand_x+self.offset, 0: 1]
#         w[i, :, :, 0: 1] = hf['W'][0, rand_y-self.offset: rand_y+self.offset, rand_x-self.offset: rand_x+self.offset, 0: 1]
#
#         # seed1 = np.random.randint(0, 99999)
#         # seed2 = np.random.randint(0, 99999)
#         if randState is not None:
#             np.random.set_state(randState)
#         seed1 = np.random.randint(0, 99999)
#         seed2 = np.random.randint(0, 99999)
#         randState = np.random.get_state()
#         #seed1 = int(time())
#         # seed2 = int(time())
#         x[i, :, :, 0:1] = random_augmentation(x[i, :, :, 0:1], fill_mode='constant', seed1=seed1, seed2=seed2, is_x=True)
#         y[i, :, :, 0:1] = random_augmentation(y[i, :, :, 0:1], fill_mode='constant', seed1=seed1, seed2=seed2, is_x=False)
#         m[i, :, :, 0:1] = random_augmentation(m[i, :, :, 0:1], fill_mode='constant', seed1=seed1, seed2=seed2, is_x=False)
#         w[i, :, :, 0:1] = random_augmentation(w[i, :, :, 0:1], fill_mode='constant', seed1=seed1, seed2=seed2, is_x=False)
#
#         y[i, :, :, 1:] = 1 - y[i, :, :, 0:1]
#         m[i, :, :, 1:] = m[i, :, :, 0:1]
#         w[i, :, :, 1:] = w[i, :, :, 0:1]
#         hf.close()
#
#     return x, y, m, w
#
#
# def example_train_batch(self, batch_size=4):
#     def range_correction(img, op):
#         if op =='x':
#             img = (img + 1.)/2.
#         elif op == 'w':
#             img = (img - 1.) / 4
#         return img.astype(np.float32)
#     x, y, m, w = self.provide_augmented(batch_size)
#     height, width = np.shape(x[0, :, :, 0])
#     output = np.zeros(shape=(4*height, batch_size*width))
#     for i in range(batch_size):
#         output[: height, width*i: width*(i+1)] = range_correction(x[i, :, :, -1], 'x')
#     for i in range(batch_size):
#         output[height: 2*height, width*i: width*(i+1)] = range_correction(y[i, :, :, -1], 'y')
#     for i in range(batch_size):
#         output[2*height: 3*height, width*i: width*(i+1)] = range_correction(m[i, :, :, -1], 'm')
#     for i in range(batch_size):
#         output[3*height: 4*height, width*i: width*(i+1)] = range_correction(w[i, :, :, -1], 'w')
#     io.imsave('C:/Users/fu/Desktop/example.tif', output.astype(np.float32))
#     plt.imshow(output)
#     plt.show()
#
#

