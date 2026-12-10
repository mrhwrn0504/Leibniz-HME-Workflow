from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from comer.datamodule import vocab
from einops import rearrange
from torch import LongTensor
from torchmetrics import Metric


class Hypothesis:
    seq: List[int]
    score: float

    def __init__(
        self,
        seq_tensor: LongTensor,
        score: float,
        direction: str,
    ) -> None:
        assert direction in {"l2r", "r2l"}
        raw_seq = seq_tensor.tolist()

        if direction == "r2l":
            result = raw_seq[::-1]
        else:
            result = raw_seq

        self.seq = result
        self.score = score

    def __len__(self):
        if len(self.seq) != 0:
            return len(self.seq)
        else:
            return 1

    def __str__(self):
        return f"seq: {self.seq}, score: {self.score}"


class ExpRateRecorder(Metric):
    def __init__(self, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)

        self.add_state("total_line", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("rec", default=torch.tensor(0.0), dist_reduce_fx="sum")
        
        self.failed_preds = []  # Store (img_base, truth, pred)
        self.all_preds = []  # Store all predictions for potential future use

    def update(self, indices_hat: List[List[int]], indices: List[List[int]], img_bases: List[str]):
        print(len(img_bases))
        for img_base, pred, truth in zip(img_bases, indices_hat, indices):
            pred_str = vocab.indices2label(pred)
            truth_str = vocab.indices2label(truth)
            self.all_preds.append((img_base, truth_str, pred_str))
            # print(f"Image: {img_base}\nTruth: {truth_str}\nPred : {pred_str}\n{'-'*30}")
            if pred_str == truth_str:
                self.rec += 1
            else:
                self.failed_preds.append((img_base, truth_str, pred_str))

            self.total_line += 1

    def compute(self) -> float:
        return self.rec / self.total_line

    def save_failed_preds(self, filepath="failed_predictions.txt"):
        with open(filepath, "w") as f:
            for img_base, truth, pred in self.failed_preds:
                f.write(f"Image: {img_base}\n")
                f.write(f"Truth: {truth}\n")
                f.write(f"Pred : {pred}\n")
                f.write("-" * 50 + "\n")
    def save_all_preds(self, filepath="all_predictions.txt"):
        with open(filepath, "w") as f:
            for img_base, truth, pred in self.all_preds:
                f.write(img_base + "\t" + pred + "\n")
'''
class ExpRateRecorder(Metric):
    def __init__(self, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)

        self.add_state("total_line", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("rec", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, indices_hat: List[List[int]], indices: List[List[int]]):
        for pred, truth in zip(indices_hat, indices):
            pred = vocab.indices2label(pred)
            truth = vocab.indices2label(truth)

            is_same = pred == truth

            if is_same:
                self.rec += 1

            self.total_line += 1

    def compute(self) -> float:
        exp_rate = self.rec / self.total_line
        return exp_rate

'''

def ce_loss(
    output_hat: torch.Tensor,
    output: torch.Tensor,
    ignore_idx: int = vocab.PAD_IDX,
    reduction: str = "mean",
    label_smoothing: float = 0.08,
    focal_gamma: float = 1.5,
) -> torch.Tensor:
    """Compute Label-Smoothed Focal Cross-Entropy Loss to suppress overconfident priors
    and focus gradient updates on hard-to-distinguish Leibniz symbols (e.g. c vs 0, q vs g).
    """
    flat_hat = rearrange(output_hat, "b l e -> (b l) e")
    flat = rearrange(output, "b l -> (b l)")
    ce = F.cross_entropy(
        flat_hat,
        flat,
        ignore_index=ignore_idx,
        reduction="none",
        label_smoothing=label_smoothing,
    )
    if focal_gamma > 0.0:
        valid_mask = flat != ignore_idx
        pt = torch.exp(-ce.detach()).clamp(min=1e-6, max=1.0)
        focal_weight = (1.0 - pt) ** focal_gamma
        ce = ce * focal_weight
        if reduction == "mean":
            return ce[valid_mask].mean() if valid_mask.any() else ce.mean()
        elif reduction == "sum":
            return ce[valid_mask].sum()
    return ce.mean() if reduction == "mean" else ce.sum()


def to_tgt_output(
    tokens: Union[List[List[int]], List[LongTensor]],
    direction: str,
    device: torch.device,
    pad_to_len: Optional[int] = None,
) -> Tuple[LongTensor, LongTensor]:
    """Generate tgt and out for indices

    Parameters
    ----------
    tokens : Union[List[List[int]], List[LongTensor]]
        indices: [b, l]
    direction : str
        one of "l2f" and "r2l"
    device : torch.device

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        tgt, out: [b, l], [b, l]
    """
    assert direction in {"l2r", "r2l"}

    if isinstance(tokens[0], list):
        tokens = [torch.tensor(t, dtype=torch.long) for t in tokens]

    if direction == "l2r":
        tokens = tokens
        start_w = vocab.SOS_IDX
        stop_w = vocab.EOS_IDX
    else:
        tokens = [torch.flip(t, dims=[0]) for t in tokens]
        start_w = vocab.EOS_IDX
        stop_w = vocab.SOS_IDX

    batch_size = len(tokens)
    lens = [len(t) for t in tokens]

    length = max(lens) + 1
    if pad_to_len is not None:
        length = max(length, pad_to_len)

    tgt = torch.full(
        (batch_size, length),
        fill_value=vocab.PAD_IDX,
        dtype=torch.long,
        device=device,
    )
    out = torch.full(
        (batch_size, length),
        fill_value=vocab.PAD_IDX,
        dtype=torch.long,
        device=device,
    )

    for i, token in enumerate(tokens):
        tgt[i, 0] = start_w
        tgt[i, 1 : (1 + lens[i])] = token

        out[i, : lens[i]] = token
        out[i, lens[i]] = stop_w

    return tgt, out


def to_bi_tgt_out(
    tokens: List[List[int]], device: torch.device
) -> Tuple[LongTensor, LongTensor]:
    """Generate bidirection tgt and out

    Parameters
    ----------
    tokens : List[List[int]]
        indices: [b, l]
    device : torch.device

    Returns
    -------
    Tuple[LongTensor, LongTensor]
        tgt, out: [2b, l], [2b, l]
    """
    l2r_tgt, l2r_out = to_tgt_output(tokens, "l2r", device)
    r2l_tgt, r2l_out = to_tgt_output(tokens, "r2l", device)

    tgt = torch.cat((l2r_tgt, r2l_tgt), dim=0)
    out = torch.cat((l2r_out, r2l_out), dim=0)

    return tgt, out
