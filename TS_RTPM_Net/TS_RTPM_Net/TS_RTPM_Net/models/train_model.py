import logging
import pathlib
import time

from common.evaluate import Metrics, METRIC_FUNS_realworld
from data.MSI import *
from data.light_field import *
from data.videos import *
from common.global_variables import *
from models.ts_rtpm import TS_RTPM
# evaluate the test/train performance
from models.ts_rtpm_net import TS_RTPM_Net
from common.useful_functions import evaluate_psnr


def build_model(args, data_loader=None, is_Train=True):
    if args.model_name == '':
        model = TS_RTPM(
            args=args,
            device=device,
        )
    else:
        model = TS_RTPM_Net(
            args=args,
            device=device,
            data_loader=data_loader,
            is_Train=is_Train
        ).to(device)

    return model


def build_optim(args, params):
    optimizer = torch.optim.Adam(params, args.lr, weight_decay=args.weight_decay)
    return optimizer


def load_model(checkpoint_file, data_loader=None):
    checkpoint = torch.load(checkpoint_file)
    args = checkpoint['args']
    model = build_model(args, data_loader)
    model.load_state_dict(checkpoint['model'])
    optimizer = build_optim(args, model.parameters())
    optimizer.load_state_dict(checkpoint['model'])
    return checkpoint, model, optimizer


def evaluate_psnr_only(model, data_loader):
    model.eval()
    start = time.perf_counter()
    batch_size = data_loader.batch_size
    with torch.no_grad():
        avg_psnr = torch.tensor([0.], device=device)
        for iter, (dataname, data), in enumerate(data_loader):
            data = data.to(device)
            output = model(data, batch_size)
            avg_psnr += evaluate_psnr(output, data, batch_size=batch_size).mean()
        avg_psnr /= len(data_loader)
        return avg_psnr, time.perf_counter() - start


def evaluate_all_metrics(model, data_loader, savedir=None, saveimg=False):
    metrics = Metrics(METRIC_FUNS_realworld)
    model.eval()
    batch_size = data_loader.batch_size
    with torch.no_grad():
        for iter, (dataname, data), in enumerate(data_loader):
            # data = data.reshape(108, 192, 3)
            # cv2.imshow('', data.numpy())
            # cv2.waitKey(0)
            data = data.to(device)
            if isinstance(model, TS_RTPM):
                data = data.squeeze(0)
                output = model(data).squeeze(dim=0).cpu().numpy()
            else:
                output = model(data, batch_size).squeeze(dim=0).cpu().numpy()
            data = data.squeeze(0).cpu().numpy()
            if batch_size > 1:
                for bs in range(batch_size):
                    metrics.push(data[bs], output[bs])
                    # output = output.reshape(bs, 108, 192, 3)
                    # cv2.imshow('', output[bs])
                    # cv2.waitKey(0)
                if saveimg:
                    for bs in range(batch_size):
                        output[bs] = 255 * (output[bs] - output[bs].min()) / (output[bs].max() - output[bs].min())
                        cv2.imwrite(savedir + dataname[0], output[bs])
            else:
                metrics.push(data, output)
                # cv2.imshow('', output)
                # cv2.waitKey(0)
                if saveimg:
                    output = 255 * (output - output.min()) / (output.max() - output.min())
                    cv2.imwrite(savedir + dataname[0], output)
    return metrics.get_metrics(), metrics


def train_epoch(args, epoch, model, data_loader, optimizer):
    model.train()
    avg_loss = 0.
    start_epoch = start_iter = time.perf_counter()
    bs = args.train_bs
    for iter, (dataname, data) in enumerate(data_loader):
        # data = data.squeeze(dim=0).to(device)
        data = data.to(device)
        output = model(data, bs)
        # T_approx, T_ref = model(data, bs)
        # plt.imshow(output[0].detach().cpu().numpy())
        # plt.show()
        loss = torch.mean(torch.norm(data.reshape(bs, -1) - output.reshape(bs, -1), dim=1))
        # loss = torch.mean(torch.norm(T_approx.reshape(bs, args.rank, -1) - T_ref.reshape(bs, args.rank, -1), dim=2))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        avg_loss = 0.99 * avg_loss + 0.01 * loss.item() if iter > 0 else loss.item()
        if iter % args.report_interval == 0:
            logging.info(
                f'Epoch = [{epoch:3d}/{args.num_epochs:3d}] '
                f'Iter = [{iter:4d}/{len(data_loader):4d}] '
                f'Loss = {loss.item():.4g} Avg Loss = {avg_loss:4g} '
                f'Time = {time.perf_counter() - start_iter:.4f}s',
            )
        start_iter = time.perf_counter()
    return avg_loss, time.perf_counter() - start_epoch


def train_rtpm_net(args):

    save_dir = args.rltdir + args.data + '/' + args.dataname + '/'
    if args.data == 'light_field':
        train_loader, val_loader, test_loader = create_data_loaders_light_field(args)
    elif args.data == 'video':
        train_loader, val_loader, test_loader = create_data_loaders_video(args)
    elif args.data == 'MSI':
        train_loader, val_loader, test_loader = create_data_loaders_MSI(args)

    # Todo: uncoment following lines for transfer learning
    # args.data = 'light_field'
    # args.dataname = 'Bunny'
    # _, _, test_loader = create_data_loaders_light_field(args)

    print("Working on data ", args.data)

    MSE = torch.zeros(args.num_epochs + 1)
    NMSE = torch.zeros(args.num_epochs + 1)
    PSNR = torch.zeros(args.num_epochs + 1)
    SSIM = torch.zeros(args.num_epochs + 1)

    pre = args.model_type + '_RTPM_'
    if args.model_name != '':
        pre += 'Net_' + args.model_name + '_'

    pre += 'R=' + str(args.rank) + '_J=' + str(args.hash_len) + '_D=' + str(args.num_sketches) + '_L=' + str(args.para_l) + '_T=' + str(args.para_t) + '_'

    if args.model_name == 'GI':
        pre += 'p=' + str(args.greedy_learn_portion) + '_C=' + str(args.num_bins_sample) + '_'
    elif args.model_name == 'GII':
        pre += 'Q=' + str(args.num_candidate) + '_'

    Path(save_dir).mkdir(parents=True, exist_ok=True)

    if args.resume:
        args.checkpoint = pathlib.Path(args.rltdir + os.path.join(args.data, args.dataname, pre, 'best_model.pt'))
        checkpoint, model, optimizer = load_model(args.checkpoint, val_loader)
        best_val_res = checkpoint['best_val_res']
        start_epoch = checkpoint['epoch']
        del checkpoint
    else:
        model = build_model(args, val_loader)
        Path(save_dir + pre + 'without_learning/').mkdir(parents=True, exist_ok=True)
        optimizer = build_optim(args, model.parameters())
        best_val_res = float('-inf')
        start_epoch = 0

    logging.info(args)

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_step_size, args.lr_gamma)

    means, performance_metrics = evaluate_all_metrics(model, test_loader, savedir=save_dir + pre + 'without_learning/', saveimg=True)
    print("model type=", args.model_type, "model name=", args.model_name, "without learning:", performance_metrics)

    if args.model_name == '':
        return

    MSE[0] = means['MSE']
    NMSE[0] = means['NMSE']
    PSNR[0] = means['PSNR']
    SSIM[0] = means['SSIM']

    for epoch in range(start_epoch, args.num_epochs):
        train_loss, train_time = train_epoch(args, epoch, model, train_loader, optimizer)
        scheduler.step()

        val_res, val_time = evaluate_psnr_only(model, val_loader)

        is_new_best = val_res > best_val_res
        best_val_res = max(best_val_res, val_res)

        if is_new_best:
            torch.save(model, save_dir + pre + 'best_model.pt')

        print('Epoch = [', epoch, '/', args.num_epochs, '] TrainLoss =', train_loss, 'ValPSNR =', val_res,
              'TrainTime =', train_time, 's ValTime =', val_time, 's')

        model = torch.load(save_dir + pre + 'best_model.pt')

        optimizer = build_optim(args, model.parameters())
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_step_size, args.lr_gamma)

        means, performance_metrics = evaluate_all_metrics(model, test_loader)

        MSE[epoch + 1] = means['MSE']
        NMSE[epoch + 1] = means['NMSE']
        PSNR[epoch + 1] = means['PSNR']
        SSIM[epoch + 1] = means['SSIM']

        print('test:', performance_metrics)

    Path(save_dir + pre + 'with_learning/').mkdir(parents=True, exist_ok=True)
    means, performance_metrics = evaluate_all_metrics(model, test_loader, savedir=save_dir + pre + 'with_learning/',
                                           saveimg=True)
    print('With learning:', performance_metrics)
    torch.save([MSE, NMSE, PSNR, SSIM], save_dir + pre + 'performance_metrics.dat')
    torch.save([model.h1, model.h2, model.h3, model.s1, model.s2, model.s3, model.U, model.V, model.W],
               save_dir + pre + 'learned_parameters.dat')
