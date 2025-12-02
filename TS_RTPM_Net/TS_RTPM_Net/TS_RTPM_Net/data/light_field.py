import os

import torch
import cv2
import numpy as np
from torch.utils.data import Dataset
from torch.utils.data import DataLoader


def ProcessRaw(args, filedir):
    if args.dataname not in ['Buddha', 'Bunny']:
        print("Wrong light field name!")
        assert False
    num_train, num_val, num_test = args.num_train, args.num_val, args.num_test
    num_total = num_train + num_val + num_test
    perm = torch.randperm(num_total)

    for i in range(num_total):
        imgdir = filedir + "/out" + str(perm[i].numpy()) + ".png"
        image = cv2.imread(imgdir, -1)
        # image = image.astype(np.float32) / 255
        # image = cv2.resize(image, (width, height))
        # cv2.imshow('', image)
        # cv2.waitKey(0)
        if i < num_train:
            cv2.imwrite(filedir + '/train' + "/out" + str(perm[i].numpy()) + ".png", image)
        elif i < num_train + num_val:
            cv2.imwrite(filedir + '/val' + "/out" + str(perm[i].numpy()) + ".png", image)
        else:
            cv2.imwrite(filedir + '/test' + "/out" + str(perm[i].numpy()) + ".png", image)


class TensorDataRun(Dataset):
    def __init__(self, root, height, width):
        """

        :param root: Path to the dataset
        :param dataname:
        :param fileind: indices of files
        """
        self.height = height
        self.width = width
        # if raw:
        self.examples = []
        for root, dirs, files in os.walk(root):
            for file in files:
                self.examples.append(os.path.join(root, file))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, item):
        fname = self.examples[item]
        image = cv2.imread(fname, -1)
        image = image.astype(np.float32) / 255
        image = cv2.resize(image, (self.width, self.height))
        image = torch.from_numpy(image)
        return fname.split('/')[-1], image


def create_datasets(args, filedir):
    train_data = TensorDataRun(
        root=filedir + '/train',
        height=args.dim1,
        width=args.dim2
    )
    val_data = TensorDataRun(
        root=filedir + '/val',
        height=args.dim1,
        width=args.dim2
    )
    test_data = TensorDataRun(
        root=filedir + '/test',
        height=args.dim1,
        width=args.dim2
    )
    return train_data, val_data, test_data


def create_data_loaders_light_field(args):
    filedir = args.rawdir + 'light_field/rectified/' + args.dataname
    if args.raw:
        ProcessRaw(args, filedir)
    train_data, val_data, test_data = create_datasets(args, filedir)
    train_loader = DataLoader(
        dataset=train_data,
        batch_size=args.train_bs,
        shuffle=True,
        num_workers=0,
        drop_last=True
        # pin_memory=True
    )
    val_loader = DataLoader(
        dataset=val_data,
        batch_size=args.val_bs,
        shuffle=True,
        num_workers=0,
        drop_last=True
        # pin_memory=True
    )
    test_loader = DataLoader(
        dataset=test_data,
        batch_size=args.test_bs,
        shuffle=True,
        num_workers=0,
        drop_last=True
        # pin_memory=True
    )
    return train_loader, val_loader, test_loader
