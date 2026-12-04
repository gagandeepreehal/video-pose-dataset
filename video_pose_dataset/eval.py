import numpy as np
import torch


def compute_errors(gt, pred):
    """
    Computation of error metrics between predicted and ground truth depths
    """
    thresh = np.maximum((gt / pred), (pred / gt))
    a1 = (thresh < 1.25).mean()
    a2 = (thresh < 1.25**2).mean()
    a3 = (thresh < 1.25**3).mean()

    rmse = (gt - pred) ** 2
    rmse = np.sqrt(rmse.mean())

    rmse_log = (np.log(gt) - np.log(pred)) ** 2
    rmse_log = np.sqrt(rmse_log.mean())

    abs_rel = np.mean(np.abs(gt - pred) / gt)

    sq_rel = np.mean(((gt - pred) ** 2) / gt)

    return abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3


def compute_masked_errors(gt, pred, mask):
    """
    Computation of error metrics between predicted and ground truth depths
    only for the masked region

    Args:
    gt: numpy array of shape (H, W) representing the ground truth depths
    pred: numpy array of shape (H, W) representing the predicted depths
    mask: numpy array of shape (H, W) representing the mask indicating the
    region of interest

    Returns:
    tuple of error metrics for the masked region:
    abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3
    """

    masked_gt = gt[mask]
    masked_pred = pred[mask]

    thresh = np.maximum((masked_gt / masked_pred), (masked_pred / masked_gt))
    a1 = (thresh < 1.25).mean()
    a2 = (thresh < 1.25**2).mean()
    a3 = (thresh < 1.25**3).mean()

    rmse = (masked_gt - masked_pred) ** 2
    rmse = np.sqrt(rmse.mean())
    if np.isinf(rmse) or np.isnan(rmse):
        rmse = 0

    rmse_log = (
        np.log(masked_gt) - np.log(masked_pred)
    ) ** 2  # RuntimeWarning: invalid value encountered in log
    rmse_log = np.sqrt(rmse_log.mean())
    if np.isinf(rmse_log) or np.isnan(rmse_log):
        rmse_log = 0

    abs_rel = np.mean(np.abs(masked_gt - masked_pred) / masked_gt)
    if np.isinf(abs_rel) or np.isnan(abs_rel):
        abs_rel = 0

    sq_rel = np.mean(((masked_gt - masked_pred) ** 2) / masked_gt)
    if np.isinf(sq_rel) or np.isnan(sq_rel):
        sq_rel = 0

    a1 = 0 if np.isnan(a1) else a1
    a2 = 0 if np.isnan(a2) else a2
    a3 = 0 if np.isnan(a3) else a3

    return abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3


@torch.no_grad()
def eval(gt, pred, mask):
    if isinstance(gt, torch.Tensor):
        gt = gt.cpu().numpy()
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy()
    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()

    B, C, H, W = gt.shape

    assert C == 1, "Channels must be 1"

    abs_rel_l, sq_rel_l, rmse_l, rmse_log_l, a1_l, a2_l, a3_l = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )

    for index in range(B):
        abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3 = compute_masked_errors(
            gt[index][0], pred[index][0], mask[index][0]
        )
        if np.isfinite(abs_rel):
            abs_rel_l += [abs_rel]
        if np.isfinite(sq_rel):
            sq_rel_l += [sq_rel]
        rmse_l += [rmse]
        if np.isfinite(rmse_log):
            rmse_log_l += [rmse_log]
        a1_l += [a1]
        a2_l += [a2]
        a3_l += [a3]
    return (
        np.mean(abs_rel_l),
        np.mean(sq_rel_l),
        np.mean(rmse_l),
        np.mean(rmse_log_l),
        np.mean(a1_l),
        np.mean(a2_l),
        np.mean(a3_l),
    )
