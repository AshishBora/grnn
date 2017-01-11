"""Implementation of IRNN Cell."""

import numpy as np
import tensorflow as tf
from tensorflow.python.ops import rnn_cell

class IRNNCell(rnn_cell.RNNCell):
    """iRNN cell: see https://arxiv.org/abs/1504.00941"""

    def __init__(self, num_units, std_dev=None, activation=tf.nn.relu):
        self._num_units = num_units
        self._activation = activation
        self._std_dev = std_dev

    @property
    def state_size(self):
        return self._num_units

    @property
    def output_size(self):
        return self._num_units

    def __call__(self, inputs, states, scope=None):
        """
        inputs : Tensor of shape [batch_size, input_dim]
        states : Tensor of shape [batch_size, self._num_units]
        Initialization:
            w_ih = random gaussian, w_hh = identity, bias = 0
        output = new_states = activation(inputs * w_ih + states * w_hh + bias).
        """
        _, input_dim = inputs.get_shape().as_list()

        with tf.variable_scope(scope or type(self).__name__):
            if self._std_dev is not None:
                w_ih_init = np.float32(self._std_dev * np.random.randn(input_dim, self._num_units))
                w_ih = tf.get_variable('w_ih', initializer= tf.constant(w_ih_init))
            else:
                w_ih = tf.get_variable('w_ih', shape=[input_dim, self._num_units])

            w_hh_init = np.float32(np.eye(self._num_units))
            w_hh = tf.get_variable('w_hh', initializer=tf.constant(w_hh_init))

            bias_init = np.float32(np.zeros((1, self._num_units)))
            bias = tf.get_variable('bias', initializer=tf.constant(bias_init))

            linear = tf.matmul(inputs, w_ih) + tf.matmul(states, w_hh) + bias
            output = self._activation(linear, name='output')
        return output, output
