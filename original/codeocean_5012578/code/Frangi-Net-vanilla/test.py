from __future__ import absolute_import
from __future__ import division
from __future__ import print_function


import logging
import os
import os.path
import tensorflow as tf
from skimage import io
from FrangiNet_model import Frangi_Net
from FrangiNet_config import Frangi_Config
from FrangiNet_layer import pixel_wise_softmax_2
from data_provider import Data_Provider


logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')


def up_sample(inputs):
    ups = tf.keras.layers.UpSampling2D(size=(4, 4), data_format='channels_last', name='up')
    outputs = ups(inputs)
    return outputs

def main_FF_test(restore_path, save_path):
    CONFIG = Frangi_Config()
    CONFIG.config_hrf_test(restore_step=0, restore_path=restore_path, save_path=save_path)

    DP = Data_Provider(num_class=CONFIG.NUM_CLASS, num_channel=CONFIG.NUM_CHANNEL)
    DP.restore_sets()

    f = Frangi_Net()
    f.multi_scale(CONFIG.x, is_training=CONFIG.is_training)
    f_raw_vessel = f.raw_vesselness
    f_raw_vessel = up_sample(f_raw_vessel) * tf.cast(CONFIG.m, dtype=tf.float32)

    saver = tf.train.Saver()

    if not os.path.exists(CONFIG.PATH_TEST_SAVE + '/valid/'):
        os.makedirs(CONFIG.PATH_TEST_SAVE + '/valid/')
    if not os.path.exists(CONFIG.PATH_TEST_SAVE + '/train/'):
        os.makedirs(CONFIG.PATH_TEST_SAVE + '/train/')
    if not os.path.exists(CONFIG.PATH_TEST_SAVE + '/test/'):
        os.makedirs(CONFIG.PATH_TEST_SAVE + '/test/')

    with tf.Session() as sess:
        saver.restore(sess, CONFIG.PATH_TEST_RESTORE % 0)
        logging.info("Model restored from file: {:}".format(CONFIG.PATH_TEST_RESTORE % CONFIG.STEP_RESTORE))
        if not os.path.exists(CONFIG.PATH_TEST_SAVE):
            os.makedirs(CONFIG.PATH_TEST_SAVE)
        for file_name in os.listdir(CONFIG.PATH_TEST_DATA):
            if file_name.endswith('.h5'):
                x_test, m_test = DP.provide_test(CONFIG.PATH_TEST_DATA + '/' + file_name)
                feed_dict = {CONFIG.x: x_test, CONFIG.m: m_test,
                             CONFIG.is_training: False}
                v_p = sess.run(f_raw_vessel, feed_dict=feed_dict)
                result = v_p[0, :, :, -1]
                if file_name in DP.valid_sets:
                    io.imsave(CONFIG.PATH_TEST_SAVE + '/valid/' + file_name.split('.')[0] + '.tif', result)
                elif file_name in DP.train_sets:
                    io.imsave(CONFIG.PATH_TEST_SAVE + '/train/' + file_name.split('.')[0] + '.tif', result)
                else:
                    io.imsave(CONFIG.PATH_TEST_SAVE + '/test/' + file_name.split('.')[0] + '.tif', result)

        sess.close()

def main_FN_test(restore_step, restore_path, save_path):
    CONFIG = Frangi_Config()
    CONFIG.config_hrf_test(restore_step=restore_step, restore_path=restore_path, save_path=save_path)

    DP = Data_Provider(num_class=CONFIG.NUM_CLASS, num_channel=CONFIG.NUM_CHANNEL)
    DP.restore_sets()

    f = Frangi_Net()
    f_logits = f.multi_scale(CONFIG.x, is_training=CONFIG.is_training)
    f_softmax = pixel_wise_softmax_2(f_logits, name='f_softmax')
    f_softmax = up_sample(f_softmax)
    f_softmax_out = f_softmax * tf.cast(CONFIG.m, dtype=tf.float32)

    if not os.path.exists(CONFIG.PATH_TEST_SAVE + '/valid/'):
        os.makedirs(CONFIG.PATH_TEST_SAVE + '/valid/')
    if not os.path.exists(CONFIG.PATH_TEST_SAVE + '/train/'):
        os.makedirs(CONFIG.PATH_TEST_SAVE + '/train/')
    if not os.path.exists(CONFIG.PATH_TEST_SAVE + '/test/'):
        os.makedirs(CONFIG.PATH_TEST_SAVE + '/test/')

    saver = tf.train.Saver()
    with tf.Session() as sess:
        saver.restore(sess, CONFIG.PATH_TEST_RESTORE % CONFIG.STEP_RESTORE)
        logging.info("Model restored from file: {:}".format(CONFIG.PATH_TEST_RESTORE % CONFIG.STEP_RESTORE))
        if not os.path.exists(CONFIG.PATH_TEST_SAVE):
            os.makedirs(CONFIG.PATH_TEST_SAVE)
        for file_name in os.listdir(CONFIG.PATH_TEST_DATA):
            if file_name.endswith('.h5'):
                x_test, m_test = DP.provide_test(CONFIG.PATH_TEST_DATA + '/' + file_name)
                feed_dict = {CONFIG.x: x_test, CONFIG.m: m_test,
                             CONFIG.is_training: False}
                v_p = sess.run(f_softmax_out, feed_dict=feed_dict)

                result = v_p[0, :, :, -1]
                if file_name in DP.valid_sets:
                    io.imsave(CONFIG.PATH_TEST_SAVE + '/valid/' + file_name.split('.')[0] + '.tif', result)
                elif file_name in DP.train_sets:
                    io.imsave(CONFIG.PATH_TEST_SAVE + '/train/' + file_name.split('.')[0] + '.tif', result)
                else:
                    io.imsave(CONFIG.PATH_TEST_SAVE + '/test/' + file_name.split('.')[0] + '.tif', result)

        sess.close()


if __name__ == '__main__':
    restore_path = '/data/ckpt/%d/model.ckpt'
    save_path = '/results/fn/'
    restore_step = 69000
    main_FN_test(restore_step=restore_step, restore_path=restore_path, save_path=save_path)
    # main_FF_test(save_path=save_path,
    #              restore_path=restore_path)
