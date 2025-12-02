import time

from common.evaluate import Metrics, METRIC_FUNS_realworld
# import scipy.io as scio
from data.MSI import *
from data.light_field import *
from data.videos import *
from common.global_variables import *
from models.plain_rtpm import plain_asym_RTPM
from models.ts_rtpm import ts_rtpm
from models.ts_rtpm_net import ts_rtpm_net
from common.utils import make_parser_reg


def compute_metrics(args, savedir, data_loader, mode, loaddir=None, initial_vectors_type="random"):
    metrics = Metrics(METRIC_FUNS_realworld)
    for iter, (dataname, data), in enumerate(data_loader):
        data = data.squeeze(dim=0).to(device)
        start = time.time()
        if mode == 'plain':
            output = plain_asym_RTPM(args, data).cpu().numpy()
        elif mode == 'dense_mul':
            output = ts_rtpm(args, data, device, dense_mul=True, initial_vectors_type=initial_vectors_type)
        elif mode == 'recursive':
            output = ts_rtpm(args, data, device, dense_mul=False)
        else:   # mode == load
            output = ts_rtpm_net(args, data, bs=1, device=device, load=True, save_dir=loaddir)
        running_time = time.time() - start
        output = output.cpu().numpy()
        metrics.push(data.cpu().numpy(), output)
        # output = output.reshape(108, 192, 3)
        # cv2.imshow('', output)
        # cv2.waitKey(0)
        # output = 255 * (output - output.min()) / (output.max() - output.min())
        cv2.imwrite(savedir + dataname[0], output)
        return metrics.get_metrics(), running_time


if __name__ == '__main__':
    # Todo: set device as "cpu" in global variables
    parser = make_parser_reg()
    args = parser.parse_args()
    save_dir = args.rltdir + args.data + '/' + args.dataname + '/' + 'comparison/ts_rtpm/'
    if args.data == 'light_field':
        train_loader, val_loader, test_loader = create_data_loaders_light_field(args)
    elif args.data == 'video':
        train_loader, val_loader, test_loader = create_data_loaders_video(args)
    elif args.data == 'MSI':
        train_loader, val_loader, test_loader = create_data_loaders_MSI(args)

    plain_means, plain_time = compute_metrics(args, save_dir + 'rtpm', test_loader, mode='plain')
    print('plain mse:', plain_means['MSE'])
    print('plain nmse:', plain_means['NMSE'])
    print('plain psnr:', plain_means['PSNR'])
    print('plain ssim:', plain_means['SSIM'])
    print('plain time:', plain_time)

    ts_means, ts_running_time = compute_metrics(args, save_dir + 'ts_rtpm_dense', test_loader, mode='dense_mul', initial_vectors_type="svd")

    print('ts mse:', ts_means['MSE'])
    print('ts nmse:', ts_means['NMSE'])
    print('ts psnr:', ts_means['PSNR'])
    print('ts ssim:', ts_means['SSIM'])
    print('ts running time:', ts_running_time)

    ts_means, ts_running_time = compute_metrics(args, save_dir + 'ts_rtpm_recursive', test_loader, mode='recursive')

    print('ts mse:', ts_means['MSE'])
    print('ts nmse:', ts_means['NMSE'])
    print('ts psnr:', ts_means['PSNR'])
    print('ts ssim:', ts_means['SSIM'])
    print('ts running time:', ts_running_time)

    pre = args.model_type + '_RTPM_'
    if args.model_name != '':
        pre += 'Net_' + args.model_name + '_'

    pre += 'R=' + str(args.rank) + '_J=' + str(args.hash_len) + '_D=' + str(args.num_sketches) + '_L=' + str(args.para_l) + '_T=' + str(args.para_t) + '_'

    if args.model_name == 'GI':
        pre += 'p=' + str(args.greedy_learn_portion) + '_C=' + str(args.num_bins_sample) + '_'
    elif args.model_name == 'GII':
        pre += 'Q=' + str(args.num_candidate) + '_'

    save_dir = args.rltdir + args.data + '/' + args.dataname + '/' + pre + 'learned_parameters.dat'

    ts_means, ts_running_time = compute_metrics(args, save_dir + 'learned_ts', test_loader, loaddir=save_dir, mode='load')
    print('ts mse:', ts_means['MSE'])
    print('ts nmse:', ts_means['NMSE'])
    print('ts psnr:', ts_means['PSNR'])
    print('ts ssim:', ts_means['SSIM'])
    print('ts running time:', ts_running_time)
