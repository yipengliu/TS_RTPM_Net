import torch
import numpy as np
# import GPUtil

# Set device
# device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
device = torch.device("cpu")
print("Running experiment on device: %s:%d" % (device.type, 0 if device.index is None else device.index))

# fix seeds for deterministic runs
random_seed_number = 0
np.random.seed(random_seed_number)
torch.manual_seed(random_seed_number)
# make cudnn backend deterministic
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False