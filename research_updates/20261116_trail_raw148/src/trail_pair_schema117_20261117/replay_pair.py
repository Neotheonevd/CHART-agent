"""No-network replay of the frozen schema candidate and its exact recorded calls."""
from study_pair import *
import replay as recorded

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    recorded.build=build_fixed
    recorded.replay(args.out)
