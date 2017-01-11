import numpy as np

eq_classes = ['one', 'two', 'three']
input_dims = {'one': 1, 'two': 0, 'three': 1}
total_time = 10

rnn_types = {'one': 'irnn', 'two': 'irnn', 'three': 'irnn'}
state_size = 10

output_dims = {'two': 1}
loss_types = {'two': 'L2'}

optimizer_type = 'adam'
learning_rate = 0.01
grad_clip = 1

max_train_iter = 2000

summary_iter = 10

checkpoint_iter = 100
checkpoint_path = None
checkpoint_dir = '/tmp/grnn_expt1/'
max_checkpoints = 5


def next_scenario():
    """Create a scenario"""
    num_rnns_val = [1, 1, 2]
    adj_mat_val = np.asarray([[0, 1, 0, 0],
                              [1, 0, 1, 1],
                              [0, 1, 0, 0],
                              [0, 1, 0, 0]])

    inputs_val = {'one': np.random.rand(1, total_time, 1),
                  'two': np.random.rand(1, total_time, 0),
                  'three': np.random.rand(2, total_time, 1)}

    # targets_val = {'two': np.random.rand(1, total_time, 1)}

    target_temp = np.zeros((1, total_time, 1))
    target_temp[:, 1:, :] = inputs_val['one'][:, :-1, :] + inputs_val['three'][0, :-1, :] + inputs_val['three'][1, :-1, :]

    targets_val = {'two': target_temp}

    return num_rnns_val, adj_mat_val, inputs_val, targets_val
