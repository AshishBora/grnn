"""Some common utils"""

import os
import shutil
import tensorflow as tf

def set_up_dir(directory, clean=False):
    if os.path.exists(directory):
        if clean:
            shutil.rmtree(directory)
    else:
        os.makedirs(directory)


def get_checkpoint_path(ckpt_dir):
    ckpt_dir = os.path.abspath(ckpt_dir)
    ckpt = tf.train.get_checkpoint_state(ckpt_dir)
    if ckpt and ckpt.model_checkpoint_path:
        ckpt_path = os.path.join(ckpt_dir,
                                 ckpt.model_checkpoint_path)
    else:
        print 'No checkpoint file found'
        ckpt_path = ''
    return ckpt_path


def get_optimizer(config):
    if config.optimizer_type == 'sgd':
        return tf.train.GradientDescentOptimizer(config.learning_rate)
    if config.optimizer_type == 'momentum':
        return tf.train.MomentumOptimizer(config.learning_rate, config.momentum)
    elif config.optimizer_type == 'rsm_prop':
        return tf.train.RMSPropOptimizer(config.learning_rate)
    elif config.optimizer_type == 'adam':
        return tf.train.AdamOptimizer(config.learning_rate)
    else:
        raise Exception('Optimizer ' + config.optimizer_type + ' not supported')


def get_train_op(loss, config):
    opt = get_optimizer(config)
    grads, trainable_vars = zip(*opt.compute_gradients(loss))
    clip_grads, _ = tf.clip_by_global_norm(grads, config.grad_clip)
    train_op = opt.apply_gradients(zip(clip_grads, trainable_vars))
    return train_op


def model_fn(inputs, targets, num_rnns, adj_mat, rnn_cells, config):

    # initialize states
    rnn_states = {}
    for i, eq_class in enumerate(config.eq_classes):
        shape = tf.convert_to_tensor([num_rnns[i], config.state_size])
        rnn_states[eq_class] = tf.zeros(shape, name='states_' + eq_class)

    # compute cumulative sum of num_rnns for easy indexing
    cum_num_rnns = {}
    cum_sum = 0
    for i, eq_class in enumerate(config.eq_classes):
        cum_num_rnns[eq_class] = cum_sum
        cum_sum += num_rnns[i]

    # forward pass
    outputs = {eq_class: [] for eq_class in config.eq_classes}
    for time in range(config.total_time):

        # concatenate rnn states
        rnn_states_concat = tf.concat(0, [rnn_states[eq_class] for eq_class in config.eq_classes])

        # compute concatenated summaries
        summaries_concat = tf.sparse_matmul(adj_mat, rnn_states_concat,
            a_is_sparse=True, name='summaries_concat')

        # deconcat summaries
        summaries = {}
        for i, eq_class in enumerate(config.eq_classes):
            start = cum_num_rnns[eq_class]
            # stop = start + num_rnns[i]
            summaries[eq_class] = tf.slice(summaries_concat,
                                           [start, 0],
                                           [num_rnns[i], config.state_size])
            summaries[eq_class] = tf.reshape(summaries[eq_class], [-1, config.state_size])

        # concat summaries with inputs
        rnn_inputs = {}
        for eq_class in config.eq_classes:
            inputs_t = inputs[eq_class][:, time, :]
            rnn_inputs[eq_class] = tf.concat(1, [inputs_t, summaries[eq_class]])

        # one step of RNN
        for eq_class in config.eq_classes:
            with tf.variable_scope(eq_class):
                if time > 0:
                    tf.get_variable_scope().reuse_variables()
                output, new_states = rnn_cells[eq_class](
                    rnn_inputs[eq_class],
                    rnn_states[eq_class],
                    scope=eq_class)
                outputs[eq_class].append(output)
                rnn_states[eq_class] = new_states

    # Get predictions from the RNN outputs
    preds = {}
    for eq_class in config.output_dims:
        with tf.variable_scope('readout_' + eq_class):
            weight = tf.get_variable('weights', shape=[config.state_size, config.output_dims[eq_class]])
            bias = tf.get_variable('bias', initializer=tf.zeros([1, config.output_dims[eq_class]]))
        pred_list = []
        for output in outputs[eq_class]:
            pred = tf.matmul(output, weight) + bias
            pred_list.append(pred)
        preds[eq_class] = tf.pack(pred_list, 1)

    # compute loss sing predictions and targets
    total_loss = 0
    for eq_class in config.output_dims:
        loss = tf.reduce_mean((targets[eq_class] - preds[eq_class])**2)
        total_loss += loss

    return total_loss
