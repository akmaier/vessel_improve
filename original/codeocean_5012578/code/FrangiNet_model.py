from FrangiNet_layer import (conv2d, elementwise2d, nonlinear2d, elementwise_sum, condition_operator, batch_norm_tensor)
import tensorflow as tf
from gaussian import gaussian_generator
import numpy as np


class Frangi_Net():

    def __init__(self):
        self.sigma_list = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
        self.kernel_size = [5, 7, 11, 13, 17, 19, 23]
        self._initialize_kernels()
        self.raw_vesselness = None

    def _initialize_kernels(self):
        self.W_xx_list = []
        self.W_yy_list = []
        self.W_xy_list = []
        for i in range(len(self.sigma_list)):
            sigma = self.sigma_list[i]
            kernel_size = self.kernel_size[i]
            g = gaussian_generator(sigma)
            xx2d, xy2d, yy2d = g.gaussian_2nd_partial()
            xx_mat = np.zeros((kernel_size, kernel_size, 1, 1), dtype=np.float32)
            yy_mat = np.zeros((kernel_size, kernel_size, 1, 1), dtype=np.float32)
            xy_mat = np.zeros((kernel_size, kernel_size, 1, 1), dtype=np.float32)
            xx_mat[:, :, 0, 0] = xx2d
            yy_mat[:, :, 0, 0] = yy2d
            xy_mat[:, :, 0, 0] = xy2d
            W_xx = tf.get_variable(initializer=xx_mat, dtype=tf.float32, name='W_xx_%d' % i, trainable=True)
            W_yy = tf.get_variable(initializer=yy_mat, dtype=tf.float32, name='W_yy_%d' % i, trainable=True)
            W_xy = tf.get_variable(initializer=xy_mat, dtype=tf.float32, name='W_xy_%d' % i, trainable=True)

            self.W_xx_list.append(W_xx)
            self.W_yy_list.append(W_yy)
            self.W_xy_list.append(W_xy)

    def _single_scale(self, patch, scale_index, name=''):
        sigma = self.sigma_list[scale_index]
        W_xx = self.W_xx_list[scale_index]
        W_yy = self.W_yy_list[scale_index]
        W_xy = self.W_xy_list[scale_index]

        conv_xx = conv2d(patch, W_xx, 'SAME', name=name+'conv_xx')
        conv_yy = conv2d(patch, W_yy, 'SAME', name=name+'conv_yy')
        conv_xy = conv2d(patch, W_xy, 'SAME', name=name+'conv_xy')

        scale_xx = tf.multiply(conv_xx, sigma**2, name=name+'scale_xx')
        scale_yy = tf.multiply(conv_yy, sigma**2, name=name+'scale_yy')
        scale_xy = tf.multiply(conv_xy, sigma**2, name=name+'scale_xy')

        xx_yy = elementwise2d(scale_xx, scale_yy, 'subtract', name=name+'xx_yy')
        xx_yy_sqr = nonlinear2d(xx_yy, 'square', name=name+'xx_yy_sqr')
        xy_sqr = nonlinear2d(scale_xy, 'square', name=name+'xy_sqr')
        b2_4ac = elementwise2d(xx_yy_sqr, xy_sqr, 'add', coefficient=[1., 4.], name=name+'b2_4ac')
        b2_4ac_sqrt = nonlinear2d(b2_4ac, 'square_root', name=name+'b2_4ac_sqrt')
        root1 = elementwise_sum(scale_xx, scale_yy, b2_4ac_sqrt, coefficient=[0.5, 0.5, 0.5], name=name+'root1')
        root2 = elementwise_sum(scale_xx, scale_yy, b2_4ac_sqrt, coefficient=[0.5, 0.5, -0.5], name=name+'root2')

        lambda1 = elementwise2d(root1, root2, 'max_abs', name=name+'lambda1')
        lambda2 = elementwise2d(root1, root2, 'min_abs', name=name+'lambda2')
        mask = condition_operator(x=[0.], y=lambda1, op='less', name=name+'less_mask')

        lambda1_sqr = nonlinear2d(lambda1, 'square', name=name+'lambda1_sqr')
        lambda2_sqr = nonlinear2d(lambda2, 'square', name=name+'lambda2_sqr')
        Rb_sqr = elementwise2d(lambda2_sqr, lambda1_sqr, 'divide', name=name+'Rb_sqr')
        S_sqr = elementwise2d(lambda1_sqr, lambda2_sqr, 'add', name=name+'S_sqr')
        a = tf.Variable(dtype=tf.float32, initial_value=-2.)
        b = tf.Variable(dtype=tf.float32, initial_value=-0.5)
        Rb_sqr_scale = elementwise2d(Rb_sqr, a, op='multiply')
        S_sqr_scale = elementwise2d(S_sqr, b, op='multiply')
        exp_Rb_sqr = nonlinear2d(Rb_sqr_scale, op='exp')
        exp_S_sqr = nonlinear2d(S_sqr_scale, op='exp')
        v_before_mask = elementwise2d(exp_Rb_sqr, elementwise2d(exp_Rb_sqr, exp_S_sqr, op='multiply'), op='subtract')
        zeros = tf.zeros(tf.shape(v_before_mask))
        vesselness = tf.where(condition=mask, x=v_before_mask, y=zeros)
        with tf.variable_scope('parameters'):
            tf.summary.scalar(name+'/a', a)
            tf.summary.scalar(name+'/b', b)

        return vesselness

    def multi_scale(self, inputs, is_training):
        for i in range(len(self.sigma_list)):
            if i == 0:
                vesselness = self._single_scale(inputs, i, name='scale%d' % i)
            else:
                temp = self._single_scale(inputs, i, name='scale%d' % i)
                vesselness = tf.maximum(vesselness, temp)

        self.raw_vesselness = vesselness
        # add the normalization here
        w1 = tf.get_variable(shape=(1, 1, 1, 2), dtype=tf.float32, name='final/w1')
        w2 = tf.get_variable(shape=(1, 1, 2, 2), dtype=tf.float32, name='final/w2')
        b1 = tf.Variable(initial_value=tf.constant(0.1, shape=[2]), name='final/b1')
        b2 = tf.Variable(initial_value=tf.constant(0.1, shape=[2]), name='final/b2')

        vesselness = conv2d(vesselness, w1, padding='SAME', name='final/conv1') + b1
        vesselness = batch_norm_tensor(vesselness, is_training=is_training, scope='final/bn1')
        vesselness = conv2d(vesselness, w2, padding='SAME', name='final/conv2') + b2

        return vesselness

