"""Train and test gRNN"""

import tensorflow as tf
import utils
import irnn
import config_hierarchical as config


def main():
    """Main function."""

    # Clear tensorflow graph
    tf.reset_default_graph()

    # Set up placeholders
    inputs = {}
    for eq_class in config.eq_classes:
        inputs[eq_class] = tf.placeholder(
            tf.float32,
            shape=[None, config.total_time, config.input_dims[eq_class]],
            name='inputs_' + eq_class
        )
    targets = {}
    for eq_class in config.output_dims:
        targets[eq_class] = tf.placeholder(
            tf.float32,
            shape=[None, config.total_time, config.output_dims[eq_class]]
        )
    num_rnns = tf.placeholder(tf.int32, shape=[len(config.eq_classes)])
    adj_mat = tf.placeholder(tf.float32, shape=[None, None])

    # Set up one RNN cell per equivalence class
    rnn_cells = {}
    for eq_class in config.eq_classes:
        rnn_cells[eq_class] = irnn.IRNNCell(config.state_size)

    # Set up the model
    loss = utils.model_fn(inputs, targets, num_rnns, adj_mat, rnn_cells, config)

    # Get the training op
    train_op = utils.get_train_op(loss, config)

    # get the initialization op
    init_ops = [tf.initialize_all_variables(), tf.initialize_local_variables()]

    # Get a new session
    sess = tf.Session()

    # Model checkpointing setup
    utils.set_up_dir(config.checkpoint_dir)
    model_saver = tf.train.Saver(tf.all_variables() + tf.local_variables(),
                                 max_to_keep=config.max_checkpoints)

    # Initialize variables
    sess.run(init_ops)

    # Load variables from checkpoint
    if not config.checkpoint_path:
        ckpt_path = utils.get_checkpoint_path(config.checkpoint_dir)
    else:
        ckpt_path = config.checkpoint_path

    if ckpt_path:  # if a previous checkpoint exists
        model_saver.restore(sess, ckpt_path)
        ckpt_global_step = int(ckpt_path.split('/')[-1].split('-')[-1])
        print 'Succesfully loaded model from {0} at step = {1}'.format(
            ckpt_path, ckpt_global_step)
        train_start_step = ckpt_global_step
    else:
        train_start_step = 0

    # # Sanity checks
    # for var in tf.all_variables():
    #     print var.name, var.get_shape()

    # Train from checkpoint step to config.max_train_iter
    for train_step in range(train_start_step, config.max_train_iter):

        # Get a new scenario
        num_rnns_val, adj_mat_val, inputs_val, targets_val = config.next_scenario()

        # Construct feed dictionary
        feed_dict = {num_rnns: num_rnns_val, adj_mat: adj_mat_val}
        for eq_class in config.eq_classes:
            feed_dict[inputs[eq_class]] = inputs_val[eq_class]
        for eq_class in config.output_dims:
            feed_dict[targets[eq_class]] = targets_val[eq_class]

        # Training step
        _, train_loss_val = sess.run([train_op, loss], feed_dict=feed_dict)

        # Printing
        if train_step % config.summary_iter == 0:
            print train_step, train_loss_val

        # Checkpointing
        if train_step % config.checkpoint_iter == 0:
            model_saver.save(sess, config.checkpoint_dir + 'snapshot.ckpt', global_step=train_step)

    # Final checkpoint
    model_saver.save(sess,
                     config.checkpoint_dir + 'snapshot.ckpt',
                     global_step=config.max_train_iter-1)

    # close the session
    sess.close()


if __name__ == '__main__':
    main()
