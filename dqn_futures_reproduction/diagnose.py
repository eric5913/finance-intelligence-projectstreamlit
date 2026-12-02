"""Trading-behaviour diagnostics: hold share, trades per day, gross (pre-cost) vs net return on test contracts."""
import glob
import os
import sys
import numpy as np
import pandas as pd
from config import ProblemConfig, N_TRAIN
from data import load_bars, make_contracts

tag = sys.argv[1] if len(sys.argv) > 1 else "real"
cs = make_contracts(load_bars())
pc = ProblemConfig()
rows = []
for algo in ["dqn", "ddqn"]:
    for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", tag, f"{algo}_seed*.pkl"))):
        r = pd.read_pickle(f)
        acts = np.concatenate([c["actions"] for c in r["curves"].values()])
        gross = net = 0.0
        for k, (name, c) in enumerate(r["curves"].items()):
            p = cs[N_TRAIN + k]["prices"]
            pos = np.r_[c["position"][:-1]]          # position held during step t+1
            ret = np.diff(np.log(p[pc.SW - 1:]))[1:len(pos) + 1]
            gross += (pos[:len(ret)] / pc.MR * ret).sum()
            net += c["log_r"].sum()
        rows.append({"run": os.path.basename(f)[:-4], "hold %": (acts == 0).mean() * 100,
                     "trades/day": (acts != 0).mean() * 46, "gross log-ret (7 ctr)": gross,
                     "net log-ret (7 ctr)": net})
print(pd.DataFrame(rows).round(3).to_string(index=False))
