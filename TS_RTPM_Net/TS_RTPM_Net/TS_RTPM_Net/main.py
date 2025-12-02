from common.global_variables import *
from models.train_model import train_rtpm_net
from common.utils import make_parser_reg


if __name__ == '__main__':
    parser = make_parser_reg()
    args = parser.parse_args()
    train_rtpm_net(args)
    print('*******************************************')
    print('Device:', device)
    print('*******************************************')
    print('args:', args)
