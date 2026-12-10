# import zipfile
from typing import List
import torch
import lightning.pytorch as pl
import torch.optim as optim
from torch import FloatTensor, LongTensor

from comer.datamodule import Batch, vocab
from comer.model.comer import CoMER
from comer.utils.utils import (ExpRateRecorder, Hypothesis, ce_loss,
                               to_bi_tgt_out)


class LitCoMER(pl.LightningModule):
    def __init__(
        self,
        d_model: int,
        # encoder
        growth_rate: int,
        num_layers: int,
        # decoder
        nhead: int,
        num_decoder_layers: int,
        dim_feedforward: int,
        dropout: float,
        dc: int,
        cross_coverage: bool,
        self_coverage: bool,
        # beam search
        beam_size: int,
        max_len: int,
        alpha: float,
        early_stopping: bool,
        temperature: float,
        # training
        learning_rate: float,
        patience: int,
        finetune: bool,
        ckpt_path: str = None,
        result_save_path: str = "all_predictions.txt",
    ):
        super().__init__()
        self.result_save_path = result_save_path
        self.save_hyperparameters()
        self.comer_model = CoMER(
                d_model=d_model,
                growth_rate=growth_rate,
                num_layers=num_layers,
                nhead=nhead,
                num_decoder_layers=num_decoder_layers,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                dc=dc,
                cross_coverage=cross_coverage,
                self_coverage=self_coverage,
            )
        if ckpt_path is not None:
             
            state_dict = torch.load(ckpt_path)["state_dict"]
            missing, unexpected = self.load_state_dict(state_dict, strict=True)
            print("Missing keys:", missing)
            print("Unexpected keys:", unexpected)
            print(f"Loaded CoMER model from checkpoint: {ckpt_path}")
        else:
            print("Training CoMER model from scratch.")
        self.exprate_recorder = ExpRateRecorder()

    def set_num_loops(self, n: int):
        """配置 Loop Transformer 迭代思考步数 (Universal Transformer Thinking Loops)"""
        if hasattr(self.comer_model, "set_num_loops"):
            self.comer_model.set_num_loops(n)

    def forward(
        self, img: FloatTensor, img_mask: LongTensor, tgt: LongTensor, context_feat: FloatTensor = None
    ) -> FloatTensor:
        """run img and bi-tgt

        Parameters
        ----------
        img : FloatTensor
            [b, 1, h, w]
        img_mask: LongTensor
            [b, h, w]
        tgt : LongTensor
            [2b, l]

        Returns
        -------
        FloatTensor
            [2b, l, vocab_size]
        """
        return self.comer_model(img, img_mask, tgt, context_feat)

    def training_step(self, batch: Batch, _):
        tgt, out = to_bi_tgt_out(batch.indices, self.device)
        if batch.context_features is not None:
            # print("Using context features in training step.")
            out_hat1 = self(batch.imgs, batch.mask, tgt, batch.context_features)
            out_hat2 = self(batch.imgs, batch.mask, tgt, None)
            out_hat = torch.cat([out_hat1, out_hat2], dim=0)
            out = torch.cat([out, out], dim=0)
        else:
            out_hat = self(batch.imgs, batch.mask, tgt, None)
        # out_hat = self(batch.imgs, batch.mask, tgt, batch.context_features)

        loss = ce_loss(out_hat, out)
        self.log("train_loss", loss, on_step=False, on_epoch=True, sync_dist=True)

        return loss

    def validation_step(self, batch: Batch, _):

        tgt, out = to_bi_tgt_out(batch.indices, self.device)
        # out_hat = self(batch.imgs, batch.mask, tgt, batch.context_features)
        out_hat = self(batch.imgs, batch.mask, tgt, None)
        loss = ce_loss(out_hat, out)
        self.log(
            "val_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

        hyps = self.approximate_joint_search(batch.imgs, batch.mask)

        self.exprate_recorder([h.seq for h in hyps], batch.indices, batch.img_bases)
        self.log(
            "val_ExpRate",
            self.exprate_recorder,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
        )
    
    def predict_step(self, batch: Batch, _):
        print("Predicting batch...")
        hyps = self.approximate_joint_search(batch.imgs, batch.mask)
    
        img_bases = batch.img_bases  # Names of cropped images
        preds = [h.seq for h in hyps]
        truths = batch.indices
    
        self.exprate_recorder.update(preds, truths, img_bases)
    def on_predict_epoch_end(self) -> None:
        exprate = self.exprate_recorder.compute()
        print(f"Validation ExpRate: {exprate}")

        self.exprate_recorder.save_all_preds(self.result_save_path)

    def approximate_joint_search(
        self, img: FloatTensor, mask: LongTensor
    ) -> List[Hypothesis]:
        return self.comer_model.beam_search(img, mask, **self.hparams)

    def configure_optimizers(self):
        # Upgraded to AdamW + CosineAnnealingLR for faster Transformer convergence and better generalization
        lr = min(float(self.hparams.learning_rate), 5e-4) if getattr(self.hparams, "finetune", False) else 3e-4
        optimizer = optim.AdamW(
            self.parameters(),
            lr=lr,
            weight_decay=1e-2,
            betas=(0.9, 0.98),
        )

        cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=40,
            eta_min=1e-6,
        )
        scheduler = {
            "scheduler": cosine_scheduler,
            "interval": "epoch",
            "frequency": 1,
        }

        return {"optimizer": optimizer, "lr_scheduler": scheduler}
