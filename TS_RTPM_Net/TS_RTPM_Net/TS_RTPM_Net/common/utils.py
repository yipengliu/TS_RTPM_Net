import argparse
from pathlib import Path
from global_variables import *


def make_parser_reg():
    parser = argparse.ArgumentParser()

    def aa(*args, **kwargs):
        parser.add_argument(*args, **kwargs)

    # non-learning
    aa("--rawdir", type=str, default='/home/kb545/cxy/datasets/', help='raw dir')
    aa("--rltdir", type=str, default='/home/kb545/cxy/TS_RTPM_Net/rlt/', help='rlt dir')
    aa("--dim1", type=int, default=128, help="asym tensor dimension 1")
    aa("--dim2", type=int, default=128, help="asym tensor dimension 2")
    aa("--dim3", type=int, default=3, help="asym tensor dimension 3")
    aa("--hash_len", type=int, default=8000, help="hash length for TS")
    aa("--rank", type=int, default=4, help="target CP rank")
    aa("--num_sketches", type=int, default=2, help="number of independent sketches")
    aa("--para_l", type=int, default=2, help="parameter for robust tensor power method")
    aa("--para_t", type=int, default=2, help="parameter for robust tensor power method")

    # training
    aa("--data", type=str, default="MSI", help="tech|video|hyper|light_field|MSI")
    aa("--dataname", type=str, default="face_ms", help="eagle|mit|friends|Buddha|Bunny|watercolors_ms|face_ms")
    # aa("--iter", type=int, default=30000, help="total iterations")
    aa("--scale", type=int, default=100, help="scale")  # not a functioning argument, assume 100

    # aa("--n_sample_rows", type=int, default=-1, help="Train with n_sample_rows rows")
    # aa("--k_sparse", type=int, default=1, help="number of values in a column of S, sketching mat")
    aa("--num_exp", type=int, default=1, help="number of times to rerun the experiment (for avg'ing results)")
    aa("--num_train", type=int, default=200, help='Number of training samples')
    aa("--num_val", type=int, default=50, help='Number of validating samples')
    aa("--num_test", type=int, default=50, help='Number of testing samples')
    aa("--train_bs", type=int, default=1, help="batch size for training")
    aa("--val_bs", type=int, default=1, help="batch size for validating")
    aa("--test_bs", type=int, default=1, help="batch size for test")
    aa("--model_type", type=str, default="TS", help="TS|FCS")
    aa("--model_name", type=str, default='GII', help="svd|minus|plus|star|GI|GII|load")

    # greedy algorithm parameters for GI/GII
    aa("--greedy_learn_portion", type=float, default=0.01, help='the portion of learned non-zero positions')
    aa("--num_bins_sample", type=int, default=3999, help='number of sampled bins')
    aa("--num_candidate", type=int, default=100, help='number of candidate of sketch vectors')

    aa("--save_fldr", type=str, default="", help="describe what kind of exp this is")
    aa("--save_file", type=str, default="", help="describe what kind of exp this is")

    aa("--S_init_method", type=str, default="pm1", help="pm1|gaussian|gaussian_pm1")

    aa("--bw", dest='bw', default=False, action='store_true', help="input images to black and white")
    aa("--dwnsmp", type=int, default=1, help="how much to downsample input images")
    aa("--random", default=False, action='store_true', help="don't learn S! Just compute error on random S")
    aa("--dense", type=int, default=-1, help="calculate dense?")
    # aa("--lr_S", type=float, default=1.0, help="learning rate scale?")
    aa("--lr", type=float, default=0.0001, help="learning rate for gradient descent")
    aa("--raw", dest='raw', type=bool, default=False, help="generate raw?")
    aa("--processPeriod", dest='processPeriod', default=True, help="process Period?")
    aa("--sketch_type", type=str, default='TS', help="TS|FCS")
    aa("--batch_size", type=int, default=100, help="batch size for initializing h")
    aa("--resume", type=bool, default=False, help='resume training?')
    aa("--weight-decay", type=float, default=0, help='Strength of weight decay regularization')
    aa("--lr-step-size", type=int, default=33, help='Period of learning rate decay')
    aa("--lr-gamma", type=float, default=0.1, help='Multiplicative factor of learning rate decay')
    aa("--num_epochs", type=int, default=50, help='Number of training epochs')
    aa("--report-interval", type=int, default=100, help='Period of loss reporting')

    aa('--data-split', choices=['val', 'test'], default='test',
                        help='Which data partition to run on: "val" or "test"')
    aa('--checkpoint', type=Path, default=f'{device}checkpoint/best_model.pt',
                        help='Path to the rtpm_net model')
    return parser
