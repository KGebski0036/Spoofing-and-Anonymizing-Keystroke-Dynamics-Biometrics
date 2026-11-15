import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf

from settings import *

@tf.keras.utils.register_keras_serializable(package='keystroke')
class MaskedPooling(tf.keras.layers.Layer):
    def call(self, inputs):
        features, keys = inputs
        mask = tf.cast(tf.not_equal(keys, 0), features.dtype)[..., None]
        
        count = tf.maximum(tf.reduce_sum(mask, axis=1), 1.0)
        mean = tf.reduce_sum(features * mask, axis=1) / count
        maximum = tf.reduce_max(features + (mask - 1.0) * 1e4, axis=1)
        
        return tf.concat([mean, maximum], axis=-1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0][0], input_shape[0][-1] * 2)


@tf.keras.utils.register_keras_serializable(package='keystroke')
class CosineClassifier(tf.keras.layers.Layer):
    def __init__(self, classes, scale=COSINE_SCALE, **kwargs):
        super().__init__(**kwargs)
        self.classes = classes
        self.scale = scale

    def build(self, input_shape):
        self.weights_matrix = self.add_weight(
            name='class_weights',
            shape=(input_shape[-1], self.classes),
            initializer='glorot_uniform',
        )

    def call(self, inputs):
        embeddings = tf.math.l2_normalize(inputs, axis=-1)
        class_weights = tf.math.l2_normalize(self.weights_matrix, axis=0)
        return self.scale * tf.matmul(embeddings, class_weights)

    def get_config(self):
        config = super().get_config()
        config.update({'classes': self.classes, 'scale': self.scale})
        return config