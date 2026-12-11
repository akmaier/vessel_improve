import tensorflow as tf
from FrangiGFL_config import FrangiGFL_Config
from FrangiNet_model import Frangi_Net
from FrangiNet_layer import pixel_wise_softmax_2
import logging
from graph_computation_thread import GraphComputationThread
from data_provider import Data_Provider
from Guided_Filter_layer import build_lr_can, deef_guided_filter_advanced
import os
from skimage import io

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')

compThread = GraphComputationThread()

def main_FrangiGFL_test(restore_step, restore_path, save_path):
    def up_sample(inputs):
        ups = tf.keras.layers.UpSampling2D(size=(4, 4), data_format='channels_last', name='up')
        outputs = ups(inputs)
        return outputs

    CONFIG = FrangiGFL_Config()
    CONFIG.config_hrf_test(restore_step, restore_path, save_path)

    inputs = CONFIG.x
    guid = build_lr_can(inputs=inputs, is_training=CONFIG.is_training)
    guid = 2.0 * (tf.nn.sigmoid(guid) - 0.5)
    preprocessed = deef_guided_filter_advanced(inputs=inputs, guid=guid, is_training=CONFIG.is_training, r=1, eps=1e-8)

    f = Frangi_Net()
    logits = f.multi_scale(inputs=preprocessed, is_training=CONFIG.is_training)
    softmax = pixel_wise_softmax_2(logits, name='softmax')
    softmax = up_sample(softmax)
    softmax *= tf.cast(CONFIG.m, dtype=tf.float32)

    DP = Data_Provider(num_class=CONFIG.NUM_CLASS, num_channel=CONFIG.NUM_CHANNEL)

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
                v_p = sess.run(softmax, feed_dict=feed_dict)
                result = v_p[0, :, :, -1]

                io.imsave(CONFIG.PATH_TEST_SAVE + file_name.split('.')[0] + '.tif', result)

        sess.close()

if __name__ == '__main__':
    restore_path = '/data/ckpt/Frangi-Net+guided-filter-layer/%d/model.ckpt'
    save_path = '/results/'
    restore_step = 48000
    main_FrangiGFL_test(restore_step=restore_step, restore_path=restore_path, save_path=save_path)