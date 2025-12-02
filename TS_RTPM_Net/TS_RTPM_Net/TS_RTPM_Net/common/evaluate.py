import argparse
import os
import pathlib
from argparse import ArgumentParser

import cv2
import numpy as np
from runstats import Statistics
from skimage.metrics import structural_similarity, peak_signal_noise_ratio


def residual(gt, pred):
    return np.linalg.norm(gt - pred)


def mse(gt, pred):
    """
    Compute Mean Squared error (MSE)
    :param gt: ground truth
    :param pred: prediction
    :return:
    """
    return np.mean((gt - pred) ** 2)


def nmse(gt, pred):
    """
    Compute Normalized Mean Squared Error (NMSE)
    :param gt:
    :param pred:
    :return:
    """
    return np.linalg.norm(gt - pred) ** 2 / np.linalg.norm(gt) ** 2


def psnr(gt, pred):
    """
    Compute Peak Signal to Noise Ratio Metric (PSNR)
    :param gt:
    :param pred:
    :return:
    """
    return peak_signal_noise_ratio(gt, pred, data_range=gt.max())


def ssim(gt, pred):
    """
    Compute Structual Similarity Index Metric (SSIM).
    :param gt:
    :param pred:
    :return:
    """
    # return compare_ssim(gt, pred, multichannel=True, data_range=gt.max())
    return structural_similarity(gt, pred, multichannel=True, data_range=gt.max())


METRIC_FUNS_realworld = dict(
    MSE=mse,
    NMSE=nmse,
    PSNR=psnr,
    SSIM=ssim,
)


class Metrics:
    """
    Maintains running statistics for a given collection of metrics.
    """
    def __init__(self, metric_funcs):
        self.metrics = {
            metric: Statistics() for metric in metric_funcs
        }

    def push(self, gt, approx):
        for metric, func in METRIC_FUNS_realworld.items():
            self.metrics[metric].push(func(gt, approx))

    def means(self):
        return {
            metric: stat.mean() for metric, stat in self.metrics.items()
        }

    def stddevs(self):
        return {
            metric: stat.stddev() for metric, stat in self.metrics.items()
        }

    def get_metrics(self):
        means = self.means()
        # stddevs = self.stddevs()
        # metric_names = sorted(list(means))
        return means

    def __repr__(self):
        means = self.means()
        stddevs = self.stddevs()
        metric_names = sorted(list(means))
        return ' '.join(f'{name} = {means[name]:.4g} +/- {2 *stddevs[name]:.4g}' for name in metric_names)


def evaluate(with_learning=True):
    args = create_arg_parser().parse_args()
    metrics = Metrics(METRIC_FUNS_realworld)

    if with_learning:
        args.predictions_path = os.path.join(args.predictions_path, 'with_learning/')
    else:
        args.predictions_path = os.path.join(args.predictions_path, 'without_learning/')

    for root, dirs, files in os.walk(args.target_path):
        for tgt_file in files:
            gt = cv2.imread(os.path.join(args.target_path, tgt_file), -1)
            gt = gt.astype(np.float32) / 255
            gt = cv2.resize(gt, (args.width, args.height))
            pred = np.load(os.path.join(args.predictions_path, tgt_file) + '.npy')
            # pred = cv2.imread(os.path.join(args.predictions_path, tgt_file), -1)
            metrics.push(gt, pred)
    return metrics


def create_arg_parser():
    parser = ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--target-path', type=pathlib.Path,
                        default='/home/kb545/cxy/datasets/light_field/rectified/Bunny/test',
                        help='Path to the ground truth data')
    parser.add_argument('--predictions-path', type=pathlib.Path,
                        default='/home/kb545/cxy/sketch_learning/Learned_Tensor_sketch/rlt/light_field/LRA_Outputs',
                        help='Path to low rank approximations')
    parser.add_argument("--height", type=int, default=128, help="asym tensor dimension 1")
    parser.add_argument("--width", type=int, default=128, help="asym tensor dimension 2")
    return parser


if __name__ == '__main__':
    metrics = evaluate()
    print(metrics)
