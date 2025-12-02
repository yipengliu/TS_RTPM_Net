import logging
from plain_rtpm import plain_asym_RTPM
from common.evaluate import Metrics, METRIC_FUNS_realworld
from data.MSI import *
from data.light_field import *
from data.videos import *
from common.global_variables import *
from common.utils import make_parser_reg


def evaluate(args, data_loader):
    metrics = Metrics(METRIC_FUNS_realworld)
    batch_size = data_loader.batch_size
    with torch.no_grad():
        for iter, (dataname, data), in enumerate(data_loader):
            data = data.to(device)
            output = torch.zeros(batch_size, args.dim1, args.dim2, args.dim3, device=device)
            for bs in range(batch_size):
                # start = time.time()
                output[bs] = plain_asym_RTPM(args, data[bs])
                # print(time.time() - start)
                metrics.push(data[bs].cpu().numpy(), output[bs].cpu().numpy())
                # cv2.imshow('', output[bs].numpy())
                # cv2.waitKey(0)
    return metrics


def run_rtpm(args):

    save_dir = args.rltdir + args.data + '/' + args.dataname + '/'

    if args.data == 'light_field':
        train_loader, val_loader, test_loader = create_data_loaders_light_field(args)
    elif args.data == 'video':
        train_loader, val_loader, test_loader = create_data_loaders_video(args)
    elif args.data == 'MSI':
        train_loader, val_loader, test_loader = create_data_loaders_MSI(args)

    print("Working on data ", args.data)

    Path(save_dir).mkdir(parents=True, exist_ok=True)

    logging.info(args)

    metrics = evaluate(args, test_loader)
    print("model=RTPM, R=", args.rank, ", metrics=", metrics)


if __name__ == '__main__':
    parser = make_parser_reg()
    args = parser.parse_args()
    run_rtpm(args)
