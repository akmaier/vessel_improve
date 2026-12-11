from __future__ import absolute_import
from __future__ import division
from __future__ import print_function


import logging
import os
import os.path
import tensorflow as tf
from FrangiNet_model import Frangi_Net
from FrangiNet_config import Frangi_Config
from FrangiNet_layer import pixel_wise_softmax_2
from FrangiNet_loss import get_loss
from data_provider import Data_Provider
from skimage import io

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')


def main_FN_train(save_path, is_restore, restore_step):
    def up_sample(inputs):
        ups = tf.keras.layers.UpSampling2D(size=(4, 4), data_format='channels_last', name='up')
        outputs = ups(inputs)
        return outputs

    CONFIG = Frangi_Config()
    CONFIG.config_hrf_train(path_train_save=save_path, is_restore=is_restore, restore_step=restore_step)
    DP = Data_Provider(num_class=CONFIG.NUM_CLASS, num_channel=CONFIG.NUM_CHANNEL)

    if is_restore:
        DP.restore_sets()
    DP.seperate_sets(CONFIG.PATH_TRAIN_DATA)
    DP.check_train_dataset()

    f = Frangi_Net()
    f_logits = f.multi_scale(CONFIG.x, is_training=CONFIG.is_training)
    f_softmax = pixel_wise_softmax_2(f_logits, name='f_softmax')
    f_logits = up_sample(f_logits)
    f_softmax = up_sample(f_softmax)

    loss_wcr, loss_fc = get_loss(f_logits, CONFIG.y, CONFIG.m, CONFIG.w)
    loss_total = loss_fc
    learning_rate_node = tf.train.exponential_decay(learning_rate=CONFIG.RATE_LEARNING,
                                                    global_step=CONFIG.STEP_GLOBAL,
                                                    decay_steps=CONFIG.STEP_DECAY,
                                                    decay_rate=CONFIG.RATE_DECAY,
                                                    staircase=True)
    train_step = tf.train.AdamOptimizer(learning_rate=learning_rate_node).minimize(loss_total, name='ADAM',
                                                                                   global_step=CONFIG.STEP_GLOBAL)

    def summary():
        with tf.variable_scope('evaluation'):
            with tf.name_scope('preparation'):
                pred = tf.cast(tf.less(x=tf.constant(0.499, tf.float32), y=f_softmax[:, :, :, -1]), dtype=tf.float32)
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
            tf.summary.scalar('loss_total', loss_total)
        with tf.variable_scope('learning_rate'):
            tf.summary.scalar('learning_rate', learning_rate_node)

    summary()

    x_bv, y_bv, m_bv, w_bv = DP.provide_valid_all()
    feed_dict_bv = {CONFIG.x: x_bv, CONFIG.y: y_bv, CONFIG.m: m_bv, CONFIG.w: w_bv,
                    CONFIG.is_training: False}
    merged = tf.summary.merge_all()
    train_step_writer = tf.summary.FileWriter(CONFIG.PATH_TRAIN_SAVE + '/train_step')
    valid_step_writer = tf.summary.FileWriter(CONFIG.PATH_TRAIN_SAVE + '/train_step/valid/')

    saver = tf.train.Saver(max_to_keep=10000000)

    with tf.Session() as sess:
        if CONFIG.IS_RESTORE:
            saver.restore(sess, CONFIG.PATH_TRAIN_RESTORE % CONFIG.STEP_RESTORE)
            logging.info("Model restored from file: {:}".format(CONFIG.PATH_TRAIN_RESTORE % CONFIG.STEP_RESTORE))
            total_step = CONFIG.STEP_RESTORE + 1
        else:
            sess.run(tf.initialize_all_variables())
            total_step = 0

        while total_step < CONFIG.STEP_OVERALL:
            x_train, y_train, m_train, w_train = DP.provide_train(CONFIG.SIZE_BATCH)
            feed_dict = {CONFIG.x: x_train, CONFIG.y: y_train, CONFIG.m: m_train,
                         CONFIG.w: w_train, CONFIG.is_training: True}

            if total_step % CONFIG.STEP_SUMMARY == 0:
                sum_train = sess.run(merged, feed_dict=feed_dict)
                train_step_writer.add_summary(sum_train, total_step)
            if total_step % CONFIG.STEP_VALID == 0:
                sum_valid = sess.run(merged, feed_dict=feed_dict_bv)
                valid_step_writer.add_summary(sum_valid, total_step)
            if total_step % CONFIG.STEP_SAVE == 0:
                model_path = CONFIG.PATH_TRAIN_SAVE + '/model/%d' % total_step
                if not os.path.exists(model_path):
                    os.makedirs(model_path)
                saver.save(sess, model_path + '/model.ckpt')
                logging.info('saving model for %s step' % str(total_step))

                prediction, input_x, input_y = sess.run([f_softmax, CONFIG.x, CONFIG.y], feed_dict_bv)
                seg_path = CONFIG.PATH_TRAIN_SAVE + 'seg/%d' % total_step
                if not os.path.exists(seg_path):
                    os.makedirs(seg_path)
                for i in range(8):
                    io.imsave(seg_path + '/pred_%d.tif' % i, prediction[i, :, :, -1])
                    io.imsave(seg_path + '/img_%d.tif' % i, input_x[i, :, :, 0])
                    io.imsave(seg_path + '/label_%d.tif' % i, input_y[i, :, :, -1])

            l_fc, _ = sess.run([loss_fc, train_step], feed_dict=feed_dict)
            logging.info('step %s: focal loss: %s' % (str(total_step), str(l_fc)))
            total_step = total_step + 1

        sess.close()


if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    save_path = '/results/'
    is_restore = False
    restore_step = 0
    main_FN_train(save_path=save_path, is_restore=is_restore, restore_step=restore_step)

