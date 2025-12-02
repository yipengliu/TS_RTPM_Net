from PIL import Image
import os

import torch
import cv2
import numpy as np
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from pathlib import Path
import matplotlib.pyplot as plt


def convertTOImage(fname, total=1000):
    vidcap = cv2.VideoCapture('../big-lowrank/raw/videos/' + fname + '.mp4')
    success, image = vidcap.read()
    count = 0
    path = "../big-lowrank/raw/videos/" + fname
    if not os.path.exists(path):
        os.makedirs(path)
    while success:
        cv2.imwrite(path + "/frame%d.jpg" % count, image)  # save frame as JPEG file
        success, image = vidcap.read()
        count += 1
        if count > total:
            break
    print("Success!")


def computeImage(total=1000):
    convertTOImage('eagle', total)
    convertTOImage('friends', total)
    convertTOImage('mit', total)


def get_fname(videoName, rawdir, N, scale, bw, dwnsmp, train_or_test):
    """
    :param videoName:
    :param rawdir:
    :param N:
    :param scale:
    :param bw:
    :param dwnsmp:
    :param type: train or test
    :return:
    """
    fname = rawdir + "raw/videos/" + videoName + "_" + train_or_test + "_" + str(N) + "_" + str(scale)
    if bw:
        fname += "_bw"
    if dwnsmp != 1:
        fname += ("_dwnsmp%d" % dwnsmp)
    return fname + ".dat"


# def processRaw(fname, N, rawdir, scale, bw=False, dwnsmp=1):
# 	perm = torch.randperm(N)
# 	for i in range(N):
# 		print(i)
# 		if i % 100 == 0:
# 			print(i)
# 		image = Image.open(rawdir + "raw/videos/" + fname + "/frame" + str(perm[i].item() + 1000) + ".jpg")
#
# 		if bw:
# 			image = np.array(image.convert('1'))
# 			# cur = torch.from_numpy(bw_np_im).float()
# 		else:
# 			image = np.array(image)
# 			image = image.reshape((image.shape[0] * image.shape[2], -1))
# 		# downsample
# 		image = image[::dwnsmp, ::dwnsmp]
#
# 		# to torch
# 		cur = torch.from_numpy(image).float()
# 		U, S, V = cur.svd()
# 		div = abs(S[0].item())
# 		if div < 1:
# 			div = 1
# 			print("Catch!")
# 			continue
# 		div /= scale
# 		cur = torch.reshape(cur, [108, 192, -1])
#
# 		# plt.imshow(cur.numpy() / 255)
# 		# plt.show()
# 		if i == 0:
# 			A_train, A_test = torch.empty((0, cur.size()[0], cur.size()[1], cur.size()[2])), torch.empty(
# 				(0, cur.size()[0], cur.size()[1], cur.size()[2]))
# 		if np.random.random() < 0.8:
# 			A_train = torch.cat((A_train, (cur / div)[None, :, :]), dim=0)
# 		else:
# 			A_test = torch.cat((A_test, (cur / div)[None, :, :]), dim=0)
# 		# del cur, U, S, V
# 		# torch.cuda.empty_cache()
# 	# IPython.embed()
# 	torch.save(A_train, get_fname(fname, rawdir, N, scale, bw, dwnsmp, "train"))
# 	torch.save(A_test, get_fname(fname, rawdir, N, scale, bw, dwnsmp, "test"))


def ProcessRaw(args, filedir):
    if args.dataname not in ['friends']:
        print("Wrong video name!")
        assert False
    num_train, num_val, num_test = args.num_train, args.num_val, args.num_test
    num_total = num_train + num_val + num_test
    perm = torch.randperm(num_total) + 50

    Path(filedir + '/train').mkdir(parents=True, exist_ok=True)
    Path(filedir + '/val').mkdir(parents=True, exist_ok=True)
    Path(filedir + '/test').mkdir(parents=True, exist_ok=True)

    for i in range(num_total):
        imgdir = filedir + "/frame" + str(perm[i].numpy()) + ".jpg"
        image = cv2.imread(imgdir, -1)
        # image = image.astype(np.float32) / 255
        # image = cv2.resize(image, (args.width, args.height))
        # cv2.imshow('', image)
        # cv2.waitKey(0)
        if i < num_train:
            cv2.imwrite(filedir + '/train' + "/frame" + str(perm[i].numpy()) + ".jpg", image)
        elif i < num_train + num_val:
            cv2.imwrite(filedir + '/val' + "/frame" + str(perm[i].numpy()) + ".jpg", image)
        else:
            cv2.imwrite(filedir + '/test' + "/frame" + str(perm[i].numpy()) + ".jpg", image)


class TensorDataRun(Dataset):
    def __init__(self, root, dim1, dim2, dim3):
        """

        :param root: Path to the dataset
        :param dataname:
        :param fileind: indices of files
        """
        self.dim1 = dim1
        self.dim2 = dim2
        self.dim3 = dim3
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
        image = cv2.resize(image, (int(image.shape[1] / 10), int(image.shape[0] / 10)))
        image = image.astype(np.float32) / 255
        image = image.reshape(self.dim1, self.dim2, self.dim3)
        image = torch.from_numpy(image)
        return fname.split('/')[-1], image


def create_datasets(args, filedir):
    train_data = TensorDataRun(
        root=filedir + '/train',
        dim1=args.dim1,
        dim2=args.dim2,
        dim3=args.dim3
    )
    val_data = TensorDataRun(
        root=filedir + '/val',
        dim1=args.dim1,
        dim2=args.dim2,
        dim3=args.dim3
    )
    test_data = TensorDataRun(
        root=filedir + '/test',
        dim1=args.dim1,
        dim2=args.dim2,
        dim3=args.dim3
    )
    return train_data, val_data, test_data


def create_data_loaders_video(args):
    filedir = args.rawdir + args.dataname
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
