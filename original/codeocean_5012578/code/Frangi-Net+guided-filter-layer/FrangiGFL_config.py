import tensorflow as tf

class FrangiGFL_Config():

    def set_placeholder(self):
        self.x = tf.placeholder(tf.float32, [None, self.SIZE_PATCH_small[0], self.SIZE_PATCH_small[1], self.NUM_CHANNEL], name='input_x')
        self.y = tf.placeholder(tf.float32, [None, self.SIZE_PATCH_big[0], self.SIZE_PATCH_big[1], self.NUM_CLASS], name='input_y')
        self.m = tf.placeholder(tf.bool, [None, self.SIZE_PATCH_big[0], self.SIZE_PATCH_big[1], self.NUM_CLASS], name='input_m')
        self.w = tf.placeholder(tf.float32, [None, self.SIZE_PATCH_big[0], self.SIZE_PATCH_big[1], self.NUM_CLASS], name='input_w')
        self.is_training = tf.placeholder(tf.bool, shape=[], name='input_is_train')

    def config_hrf_train(self, path_train_save, is_restore, restore_step):
        self.PATH_TRAIN_DATA = '/data/'
        self.PATH_TRAIN_SAVE = path_train_save
        self.PATH_TRAIN_RESTORE = '/data/ckpt/Frangi-Net+guided-filter-layer/%d/model.ckpt'

        self.NUM_CHANNEL = 1
        self.NUM_CLASS = 2

        self.SIZE_PATCH_small = (584, 876)
        self.SIZE_PATCH_big = (2336, 3504)

        self.SIZE_BATCH = 3
        self.STEP_SUMMARY = 10
        self.STEP_SAVE = 50
        self.STEP_VALID = 50
        self.STEP_OVERALL = 60001
        self.STEP_RESTORE = restore_step

        self.IS_RESTORE = is_restore
        self.RATE_LEARNING = 1e-4
        self.RATE_DECAY = 0.9
        self.STEP_DECAY = 2000
        self.STEP_GLOBAL = tf.Variable(0., name='glob_step')
        self.SIZE_IMG = (584, 876)

        self.set_placeholder()

    def config_hrf_test(self, restore_step, restore_path, save_path):
        self.PATH_TEST_DATA = '/data/'
        self.PATH_TEST_SAVE = save_path
        self.PATH_TEST_RESTORE = restore_path
        self.STEP_RESTORE = restore_step

        self.NUM_CHANNEL = 1
        self.NUM_CLASS = 2

        self.SIZE_PATCH_small = (584, 876)
        self.SIZE_PATCH_big = (2336, 3504)


        self.set_placeholder()

