"""Stream one observation at a time, paired with its outgoing command."""

import numpy as np
import webdataset as wds


def write_sample(writer, step, sample, action=None, **metadata):
    sample["__key__"] = f"{step:06d}"
    sample["action.npy"] = np.zeros(8) if action is None else action
    sample["json"].update(step=step, has_action=action is not None, **metadata)
    writer.write(sample)


def read_episode(path):
    return wds.WebDataset([str(path)], shardshuffle=False).decode("rgb8")
