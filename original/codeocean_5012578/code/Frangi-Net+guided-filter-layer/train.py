import tensorflow as tf
from FrangiGFL_config import FrangiGFL_Config
from FrangiNet_model import Frangi_Net
from FrangiNet_layer import pixel_wise_softmax_2
import logging
from graph_computation_thread import GraphComputationThread
from FrangiGFL_loss import get_loss
from data_provider import Data_Provider
from Guided_Filter_layer import build_lr_can, deef_guided_filter_advanced
import os
import numpy as np
from skimage import io
import sys

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')

compThread = GraphComputationThread()


def main_FrangiGFL_train(path_train_save, reg_sim, is_restore=False, restore_step=0):
    def up_sample(inputs):
        ups = tf.keras.layers.UpSampling2D(size=(4, 4), data_format='channels_last', name='up')
        outputs = ups(inputs)
        return outputs

    global compThread
    conf = tf.ConfigProto()
    conf.gpu_options.per_process_gpu_memory_fraction = 0.5

    CONFIG = FrangiGFL_Config()
    CONFIG.config_hrf_train(path_train_save, is_restore, restore_step)

    DP = Data_Provider(num_class=CONFIG.NUM_CLASS, num_channel=CONFIG.NUM_CHANNEL)
    if is_restore:
        DP.restore_sets()
    DP.seperate_sets(CONFIG.PATH_TRAIN_DATA)
    DP.check_train_dataset()

    x_bv, y_bv, m_bv, w_bv = DP.provide_valid_all()
    feed_dict_bv = {CONFIG.x: x_bv, CONFIG.y: y_bv, CONFIG.m: m_bv, CONFIG.w: w_bv,
                    CONFIG.is_training: False}

    inputs = CONFIG.x
    # preprocess images with guided filter layer
    guid = build_lr_can(inputs=inputs, is_training=CONFIG.is_training)
    guid = 2.0 * (tf.nn.sigmoid(guid) - 0.5)
    preprocessed = deef_guided_filter_advanced(inputs=inputs, guid=guid, is_training=CONFIG.is_training, r=1, eps=1e-8)
    # use Frangi-Net to segment preprocessed images
    f = Frangi_Net()
    logits = f.multi_scale(inputs=preprocessed, is_training=CONFIG.is_training)
    softmax = pixel_wise_softmax_2(logits, name='softmax')
    logits = up_sample(logits)
    softmax = up_sample(softmax)
    # define loss and the training procedure
    loss_sim = tf.losses.mean_squared_error(predictions=tf.boolean_mask(up_sample(preprocessed), CONFIG.m[:, :, :, -1:]),
                                            labels=tf.boolean_mask(up_sample(CONFIG.x), CONFIG.m[:, :, :, -1:]))
    loss_wcr, loss_fc = get_loss(logits, CONFIG.y, CONFIG.m, CONFIG.w)
    total_loss = loss_fc + reg_sim * loss_sim

    learning_rate_node = tf.train.exponential_decay(learning_rate=CONFIG.RATE_LEARNING,
                                                    global_step=CONFIG.STEP_GLOBAL,
                                                    decay_steps=CONFIG.STEP_DECAY,
                                                    decay_rate=CONFIG.RATE_DECAY,
                                                    staircase=True)
    train_step = tf.train.AdamOptimizer(learning_rate=learning_rate_node).minimize(total_loss, global_step=CONFIG.STEP_GLOBAL)

    def summary():
        with tf.variable_scope('evaluation'):
            with tf.name_scope('preparation'):
                pred = tf.cast(tf.less(x=tf.constant(0.499, tf.float32), y=softmax[:, :, :, -1]), dtype=tf.float32)
                one = tf.equal(tf.boolean_mask(CONFIG.y[:, :, :, -1], CONFIG.m[:, :, :, -1]), tf.constant(1, tf.float32))
                zero = tf.equal(tf.boolean_mask(CONFIG.y[:, :, :, -1], CONFIG.m[:, :, :, -1]), tf.constant(0, tf.float32))
                pred_one = tf.equal(tf.boolean_mask(pred, CONFIG.m[:, :, :, -1]), tf.constant(1, tf.float32))
                pred_zero = tf.equal(tf.boolean_mask(pred, CONFIG.m[:, :, :, -1]), tf.constant(0, tf.float32))
            with tf.name_scope('confusion_matrix'):
                with tf.name_scope('true_positive'):
                    tp = tf.cast(tf.logical_and(one, pred_one), dtype=tf.float32, name='tp')
                    tp = tf.reduce_mean(tp)
                with tf.name_scope('true_negative'):
                    tn = tf.cast(tf.logical_and(zero, pred_zero), dtype=tf.float32, name='tn')
                    tn = tf.reduce_mean(tn)
                with tf.name_scope('false_positive'):
                    fp = tf.cast(tf.logical_and(one, pred_zero), dtype=tf.float32, name='fp')
                    fp = tf.reduce_mean(fp)
                with tf.name_scope('false_negative'):
                    fn = tf.cast(tf.logical_and(zero, pred_one), dtype=tf.float32, name='fn')
                    fn = tf.reduce_mean(fn)
            with tf.name_scope('high_level_eval'):
                with tf.name_scope('recall'):
                    recall = tp/(tp+fn)
                with tf.name_scope('precision'):
                    precision = tp/(tp+fp)
                with tf.name_scope('specificity'):
                    specificity = tn/(tn+fp)
                with tf.name_scope('accuracy'):
                    accuracy = (tp+tn)/(tp+tn+fp+fn)
                with tf.name_scope('F1_score'):
                    F1_score = 2*recall*precision/(recall+precision)


        #----------------- summary ----------------#
        with tf.variable_scope('summary_evaluation'):
            tf.summary.scalar('tp', tp)
            tf.summary.scalar('tn', tn)
            tf.summary.scalar('fp', fp)
            tf.summary.scalar('fn', fn)
            tf.summary.scalar('recall', recall)
            tf.summary.scalar('precision', precision)
            tf.summary.scalar('specificity', specificity)
            tf.summary.scalar('accuracy', accuracy)
            tf.summary.scalar('F1_score', F1_score)
        #----------------- summary ----------------#
        with tf.variable_scope('summary_loss'):
            tf.summary.scalar('loss_cross_weighted', loss_wcr)
            tf.summary.scalar('loss_focal', loss_fc)
            tf.summary.scalar('loss_total', total_loss)
        with tf.variable_scope('learning_rate'):
            tf.summary.scalar('learning_rate', learning_rate_node)

    summary()

    saver = tf.train.Saver(max_to_keep=10000000)
    merged_summary = tf.summary.merge_all()
    train_writer = tf.summary.FileWriter(CONFIG.PATH_TRAIN_SAVE + '/train_step/')
    valid_writer = tf.summary.FileWriter(CONFIG.PATH_TRAIN_SAVE + '/train_step/valid/')


    sess = tf.Session()

    if CONFIG.IS_RESTORE:
        saver.restore(sess, CONFIG.PATH_TRAIN_RESTORE % CONFIG.STEP_RESTORE)
        total_step = CONFIG.STEP_RESTORE + 1
    else:
        sess.run(tf.global_variables_initializer())
        total_step = 0

    compThread.setSession(sess)
    start = True
    batch_data_new = None
    while total_step < CONFIG.STEP_OVERALL:
        if start:
            batch_data = DP.provide_train(CONFIG.SIZE_BATCH)
            start = False
        else:
            batch_data = batch_data_new

        x_data, y_data, m_data, w_data = batch_data
        feed_dict = {CONFIG.x: x_data, CONFIG.y: y_data, CONFIG.m: m_data, CONFIG.w: w_data,
                     CONFIG.is_training: True}

        if total_step % CONFIG.STEP_VALID == 0:
            sum_valid = sess.run(merged_summary, feed_dict_bv)
            valid_writer.add_summary(sum_valid, total_step)

        if total_step % CONFIG.STEP_SAVE == 0:
            model_path = CONFIG.PATH_TRAIN_SAVE + 'model/%d/' % total_step
            if not os.path.exists(model_path):
                os.makedirs(model_path)
            saver.save(sess, model_path + 'model.ckpt')

            parameters = [softmax, CONFIG.x, CONFIG.y, CONFIG.m, CONFIG.w]
            pred_log, crop_x, crop_y, crop_m, crop_w = sess.run(parameters, feed_dict_bv)
            seg_path = CONFIG.PATH_TRAIN_SAVE + 'seg/%d' % total_step
            if not os.path.exists(seg_path):
                os.makedirs(seg_path)
            for i in range(5):
                io.imsave(seg_path + '/pred_%d.tif' % i, pred_log[i, :, :, -1])
                io.imsave(seg_path + '/img_%d.tif' % i, crop_x[i, :, :, 0])
                io.imsave(seg_path + '/label_%d.tif' % i, crop_y[i, :, :, -1])
                io.imsave(seg_path + '/msk_%d.tif' % i, crop_m[i, :, :, 0] * crop_w[i, :, :, 0])

        if total_step % CONFIG.STEP_SUMMARY == 0:
            parameters = [merged_summary, total_loss, train_step]
        else:
            parameters = [total_loss, train_step]

        compThread.setParameters(parameters, feed_dict)
        compThread.start()
        if total_step + 1 < CONFIG.STEP_OVERALL:
            batch_data_new = DP.provide_train(CONFIG.SIZE_BATCH)
        else:
            batch_data_new = None
        compThread.join()

        if total_step % CONFIG.STEP_SUMMARY == 0:
            sum_train, loss, _ = compThread.getResult()
            train_writer.add_summary(sum_train, total_step)
        else:
            loss, _ = compThread.getResult()

        logging.info('Training loss in step %s: %s', str(total_step), str(loss))
        total_step = total_step + 1

        if np.isnan(loss):
            break


    sess.close()
    
if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    save_path = '/results/'
    is_restore = True
    restore_step = 48000
    reg_sim = 0
    main_FrangiGFL_train(path_train_save=save_path, reg_sim=reg_sim, is_restore=is_restore, restore_step=restore_step)

