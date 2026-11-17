"""No-network replay; includes binding execution after actual recorded raw output."""
from study_bound import *
import replay as recorded

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    recorded.build=build_bound
    recorded.replay(args.out)
