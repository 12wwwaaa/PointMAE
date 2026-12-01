"""Compare independent full-model replays from the same within-task checkpoint."""
import sys
import numpy as np
import torch

reference = torch.load(sys.argv[1], map_location="cpu")
actual = torch.load(sys.argv[2], map_location="cpu")
TOLERANCE = 3e-4
maximum = [0.0]


def check(a, b, path=""):
    if path in {".best_metric", ".feature_metrix"}:
        return
    if torch.is_tensor(a):
        if a.numel():
            maximum[0] = max(maximum[0], (a.double() - b.double()).abs().max().item())
        torch.testing.assert_close(a, b, rtol=1e-3, atol=TOLERANCE, msg=path)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b, err_msg=path)
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            check(a[key], b[key], path + "." + str(key))
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            check(x, y, path + "[%d]" % i)
    else:
        if isinstance(a, float) and isinstance(b, float):
            assert abs(a - b) <= TOLERANCE, (path, a, b)
        else:
            assert a == b, (path, a, b)


check(reference, actual)
assert actual["phase"] == "boundary"
assert actual["ewc_state"]["tasks"] == actual["task_id"]
assert sum(v.abs().sum().item() for v in actual["ewc_state"]["fisher"].values()) > 0
print("REPLAY_MATCH_WITHIN_TOLERANCE task=%d optimizer=%s max_tensor_abs_diff=%.12g tolerance=%.12g" %
      (actual["task_id"], actual["optimizer_type"], maximum[0], TOLERANCE))
