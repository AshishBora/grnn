import numpy as np

eq_classes = ['one', 'two', 'three']
input_dims = {'one': 1, 'two': 1, 'three': 1}
total_time = 10

rnn_types = {'one': 'irnn', 'two': 'irnn', 'three': 'irnn'}
state_size = 10

output_dims = {'three': 1}
loss_types = {'three': 'L2'}

gap = 2

optimizer_type = 'adam'
learning_rate = 0.01
grad_clip = 1

max_train_iter = 4000

summary_iter = 10

checkpoint_iter = 100
checkpoint_path = None
checkpoint_dir = '/tmp/grnn_expt1/'
max_checkpoints = 5


def next_scenario():
    """Create a scenario"""

    num_rnns_val = [1, 1, 1]

    adj_mat_val = np.asarray([[0, 0, 0],
                              [1, 0, 0],
                              [0, 1, 0]])

    inputs_val = {'one': np.random.rand(1, total_time, 1),
                  'two': np.random.rand(1, total_time, 1),
                  'three': np.random.rand(1, total_time, 1)}

    # Test 1 : targets independent of inputs => large loss
    # targets_val = {'three': np.random.rand(1, total_time, 1)}

    # Test 2 : target same as input => very low loss, very quickly
    # targets_val = {'three': inputs_val['three']}

    # Test 3 : target identically zero => very low loss, very quickly
    target_temp = np.zeros((1, total_time, 1))

    # Test 4 : target same as the actual one, but adj_mat_val has all zeros.
    #          high error

    # Test 5 : Actual. Very low error after a moderately large number of steps.
    target_temp = np.zeros((1, total_time, 1))
    target_temp[:, gap:, :] = inputs_val['one'][:, :-gap, :]
    targets_val = {'three': target_temp}

    return num_rnns_val, adj_mat_val, inputs_val, targets_val
