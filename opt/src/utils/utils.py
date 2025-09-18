import os
import random

import numpy as np


def init_seed():
    np.random.seed(0)
    random.seed(0)


def project_path():
    return os.path.join(
        os.path.dirname(
            os.path.abspath(__file__)
        ),
        "..",
        ".."
    )


def model_dir(model_name):
    return os.path.join(
        project_path(),
        "models",
        model_name
    )

def auto_increment_run_suffix(name: str, pad=3):
    suffix = name.split("-")[-1]
    next_suffix = str(int(suffix) + 1).zfill(pad)
    return name.replace(suffix, next_suffix)

# movie-predictor-001  =>  ["movie", "predictor", "001"][-1]  =>  int("001")  =>  1+1  =>  str(2)  =>  "2".zfill(3)  =>  "002" : next_suffix
# movie-predictor-002
# movie-predictor-003
