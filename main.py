import os
from os import path as opath

from mypylibs.optical_flow import optical_flow

ROOT_IN = 'in'
ROOT_OUT = 'out'
EXT = 'mp4'

def main(case: int):

    in_path = opath.join(ROOT_IN, f'{case:02}.{EXT}')
    if not opath.exists(in_path):
        raise FileNotFoundError(in_path)

    os.makedirs(ROOT_OUT, exist_ok=True)
    optical_flow(in_path, opath.join(ROOT_OUT, f'{case:02}_of.{EXT}'))


if __name__ == '__main__':

    case = 0
    while(True):
        case += 1
        try:
            main(case)
        except FileNotFoundError:
            break
