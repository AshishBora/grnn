import numpy as np

eq_classes = ['one']
input_dims = {'one': 1}
total_time = 3

rnn_types = {'one': 'irnn'}
state_size = 10

output_dims = {'one': 1}
loss_types = {'one': 'L2'}

optimizer_type = 'adam'
learning_rate = 0.01
grad_clip = 1

max_train_iter = 1000

summary_iter = 10

checkpoint_iter = 100
checkpoint_path = None
checkpoint_dir = '/tmp/grnn_expt1/'
max_checkpoints = 5


def next_scenario():
    """Create a scenario"""
    num_rnns_val = [1]
    adj_mat_val = np.asarray([[0]])

    # shape = [num_rnns, total_time, input_dims]
    inputs_val = {'one': np.random.rand(1, total_time, 1)}

    # inputs = targets for testing
    targets_val = {'one' : inputs_val['one']}

    return num_rnns_val, adj_mat_val, inputs_val, targets_val
