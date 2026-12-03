import cv2
import pytorch_lightning as L
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from torch import nn, optim
from torch.utils.data import DataLoader

import wandb

from ..models import MODEL_NAMES, model_factory
from ..utils.train_helpers import VideoPoseDataset, eval, visualize_frame


class SimpleResNet(L.LightningModule):
    def __init__(
        self,
        learning_rate: float = 1e-3,
        model_name: str = "resnet50",
    ):
        super().__init__()
        self.learning_rate = learning_rate
        self.model_name = model_name
        self.model = model_factory(model_name, 18)
        self.criterion = nn.MSELoss()

    def forward(self, x: torch.Tensor):
        return self.model(x).view(-1, 6, 3)

    def training_step(self, batch, batch_idx):
        img, img_norm, trajectory = batch
        output = self(img_norm)
        loss = self.criterion(output, trajectory)

        # import pdb; pdb.set_trace()

        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )

        if batch_idx % 100 == 0:
            vis = visualize_frame(img, trajectory, output)
            vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            cv2.imwrite(f"outputs/train_vis_{self.global_step}.png", vis)
            wandb.log(
                {"train/visualization": wandb.Image(vis_rgb)},
                step=self.global_step,
            )

            trajectory_mask = torch.ones_like(output[:, :, 0])
            eval_metrics = eval(trajectory, output, trajectory_mask)

            # Log metrics
            for metric_key in eval_metrics:
                self.log(f"train/{metric_key}", eval_metrics[metric_key])

        return loss

    def validation_step(self, batch, batch_idx):
        img, img_norm, trajectory = batch
        output = self(img_norm)

        loss = self.criterion(output, trajectory)
        self.log(
            "val_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )

        # Log visuals on validation step
        if batch_idx % 10 == 0:
            vis = visualize_frame(img, trajectory, output)
            vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            cv2.imwrite(f"outputs/val_vis_{self.global_step}.png", vis)
            wandb.log(
                {"val/visualization": wandb.Image(vis_rgb)},
                step=self.global_step,
            )

            trajectory_mask = torch.ones_like(output[:, :, 0])
            eval_metrics = eval(trajectory, output, trajectory_mask)

            # Log metrics
            for metric_key in eval_metrics:
                self.log(f"val/{metric_key}", eval_metrics[metric_key])

        return loss

    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=self.learning_rate)
        return optimizer


def main(args):
    torch.set_float32_matmul_precision("medium")
    L.seed_everything(42)

    # Initialize dataset
    dataset = VideoPoseDataset()
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    train_loader = DataLoader(
        train_dataset, batch_size=16, shuffle=True, num_workers=4
    )
    val_loader = DataLoader(
        val_dataset, batch_size=16, shuffle=False, num_workers=4
    )

    # Initialize WandB logger
    wandb_logger = WandbLogger(project="video-pose-estimation")

    model_checkpoint = args.model_checkpoint
    model_name = args.model_name
    learning_rate = args.learning_rate
    max_epochs = args.max_epochs
    log_every_n_steps = args.log_every_n_steps

    if model_checkpoint is None:
        # Training arguments
        model = SimpleResNet(
            learning_rate=learning_rate,
            model_name=model_name,
        )
    else:
        model = SimpleResNet.load_from_checkpoint(model_checkpoint)

    # Train the model
    trainer = L.Trainer(
        max_epochs=max_epochs,
        logger=wandb_logger,
        callbacks=[
            ModelCheckpoint(monitor="val_loss"),
            LearningRateMonitor(logging_interval="step"),
        ],
        log_every_n_steps=log_every_n_steps,
        precision="bf16-mixed",
    )

    trainer.fit(
        model, train_dataloaders=train_loader, val_dataloaders=val_loader
    )


if __name__ == "__main__":
    # TODO: rename train.py to pretrain.py
    # TODO: NuScenes dataloader
    # TODO: NuScenes training script `finetune.py`
    import argparse

    parser = argparse.ArgumentParser(
        description="Train a video pose estimation model."
    )

    parser.add_argument(
        "--model_checkpoint",
        type=str,
        default="video-pose-estimation/51760o5h/checkpoints/epoch=1-step=2504.ckpt",  # noqa
        help="Path to the model checkpoint.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="resnet50",
        help="Name of the model.",
        choices=MODEL_NAMES,
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-3,
        help="Learning rate for training.",
    )
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=100,
        help="Maximum number of epochs for training.",
    )
    parser.add_argument(
        "--log_every_n_steps",
        type=int,
        default=50,
        help="Logging frequency in terms of steps.",
    )

    args = parser.parse_args()

    main(args)
