from tqdm import tqdm
import os
import pandas as pd
import pathlib
import numpy as np
from datetime import datetime
import json

from tensorboard.backend.event_processing.event_multiplexer import EventMultiplexer

def load_logs_from_dir(root_dir):

    root_dir = pathlib.Path(root_dir)
    '''
    model_dirs = []
    for root, subdirs, files in os.walk(root_dir):
        if "ds_config.json" not in files:
            continue
        if "deepspeed.log" not in files:
            print(f"Warning: {root} was never started! Skipping...")
            continue
        root = pathlib.Path(root)
        model_name = str(root.parent).removeprefix(str(root_dir) + "/")
        model_dirs.append(pathlib.Path(root))
    '''

    event_m = EventMultiplexer().AddRunsFromDirectory(str(root_dir))
    event_m.Reload()

    results = {}
    for run in list(event_m.Runs().keys()):
        acc = event_m.GetAccumulator(run)
        tags = acc.Tags()
        r = {}

        scalars = tags["scalars"]
        if len(scalars) != 0:
            # convert to dict
            r.update({s:[{"wall_time":x.wall_time, "step": x.step, "value": x.value} for x in acc.Scalars(s)] for s in scalars})

        tensors = tags["tensors"]
        if "args/text_summary" in tensors:
            args = json.loads(acc.Tensors("args/text_summary")[0].tensor_proto.string_val[0])
            r["training_args"] = args


        if len(r) == 0:
            continue

        results[run] = r

    data = pd.DataFrame(results).T
    return data

def extract_series(x, f):
    return x.apply(lambda t: pd.Series([y["value"] for y in t]).agg(f) if not isinstance(t, float) else np.nan)

def agg_logs(dataframe, columns={}):
    ''' Extract aggregated results from tensorboard logs loaded with `load_logs_from_dir`.
    Columns is a mapping of col_name: func, where func can be anything accepted by pd.Series.agg!
    Handling of NaN: Whenever an NaN occurs its not passed to agg, but rather passed on into the final results.
    '''
    summary = pd.DataFrame(index=dataframe.index)
    for key, f in columns.items():
        summary[key] = extract_series(dataframe[key], f)
    return summary

def get_experiment_duration(logs):
    ''' Returns difference between first and last log entry '''
    if isinstance(logs, str):
        logs = load_logs_from_dir(logs)

    start = logs.applymap(lambda x: datetime.fromtimestamp(min([y["wall_time"] for y in x])) if not isinstance(x, float) else datetime.now()).min().min()
    end = logs.applymap(lambda x: datetime.fromtimestamp(min([y["wall_time"] for y in x]) if not isinstance(x, float) else 0)).max().max()
    return end - start