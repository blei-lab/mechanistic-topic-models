import shutil
from pathlib import Path
from typing import Optional, Union

import lightning.pytorch as pl
import torch
import torch.nn.functional as F
import wandb
from jaxtyping import Float
from names_generator import generate_name
from torch import nn
from torch.distributions import Dirichlet
from torch.utils.data import DataLoader, Dataset


class DVAEDataset(Dataset):
    def __init__(self, dataset: Dataset, feature_key: Optional[str]):
        self.dataset = dataset
        self.feature_key = feature_key

    def __getitem__(self, index: int):
        if self.feature_key is None:
            return self.dataset[index][0]
        else:
            return self.dataset[index][self.feature_key]

    def __len__(self) -> int:
        return len(self.dataset)


class DVAEDataModule(pl.LightningDataModule):
    """LightningDataModule for the DVAE model."""

    def __init__(
        self,
        splits: dict[str, Dataset],
        feature_key: Optional[str],
        batch_size: int = 1,
        num_workers: int = 6,
        persistent_workers: bool = True,
        shuffle: bool = True,
    ):
        super().__init__()
        self.splits = splits
        self.feature_key = feature_key
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.persistent_workers = persistent_workers
        self.shuffle = shuffle

    def setup(self, stage: Optional[str] = None):
        self.train_dataset = DVAEDataset(self.splits["train"], self.feature_key)

        if "test" in self.splits:
            self.valid_dataset = DVAEDataset(self.splits["test"], self.feature_key)
        else:
            self.valid_dataset = None

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            persistent_workers=self.persistent_workers,
        )

    def val_dataloader(self) -> DataLoader:
        if self.valid_dataset is None:
            return None

        return DataLoader(
            self.valid_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=self.persistent_workers,
        )


def calc_epsilon(p, alpha):
    sqrt_alpha = torch.sqrt(9 * alpha - 3)
    powza = torch.pow(p / (alpha - 1 / 3), 1 / 3)
    return sqrt_alpha * (powza - 1)


def gamma_h_boosted(epsilon, u, alpha):
    """
    Reparameterization for gamma rejection sampler with shape augmentation.
    """
    B = u.shape[0]
    K = alpha.shape[1]
    r = torch.arange(B, device=alpha.device)
    rm = torch.reshape(r, (-1, 1, 1)).float()
    alpha_vec = torch.tile(alpha, (B, 1)).reshape((B, -1, K)) + rm
    u_pow = torch.pow(u, 1.0 / alpha_vec) + 1e-10
    return torch.prod(u_pow, axis=0) * gamma_h(epsilon, alpha + B)


def gamma_h(eps, alpha):
    b = alpha - 1 / 3
    c = 1 / torch.sqrt(9 * b)
    v = 1 + (eps * c)
    return b * (v**3)


def rsvi(alpha):
    B = 10
    gam = torch.distributions.Gamma(alpha + B, 1).sample().to(alpha.device)
    eps = calc_epsilon(gam, alpha + B).detach().to(alpha.device)
    u = torch.rand((B, alpha.shape[0], alpha.shape[1]), device=alpha.device)
    doc_vec = gamma_h_boosted(eps, u, alpha)
    # normalize
    gam = doc_vec
    doc_vec = gam / torch.reshape(torch.sum(gam, dim=1), (-1, 1))
    z = doc_vec.reshape(alpha.shape)
    return z


class DVAE(pl.LightningModule):
    def __init__(self, vocab_size, num_topics, feature_key, alpha=0.01, beta=1.0):
        super().__init__()

        self.vocab_size = vocab_size
        self.num_topics = num_topics
        self.feature_key = feature_key
        # Note: self.alpha is the Dirichlet prior hyperparameter as follows: θ ~ Dirichlet(α/K). It should not be confused with the alpha/alpha_prior local variables, which refer to local Dirichlet parameters.
        self.alpha = alpha
        self.beta = beta

        # These are set in the `fit_model` method.
        self.num_documents = None
        self.use_rsvi = None
        self.lr = None

        # encoder
        self.encoder = nn.Sequential(
            nn.Linear(in_features=self.vocab_size, out_features=100),
            nn.ReLU(),
            nn.Dropout(p=0.25),
            nn.Linear(in_features=100, out_features=self.num_topics),
        )
        self.encoder_norm = nn.BatchNorm1d(
            num_features=self.num_topics, eps=0.001, momentum=0.001, affine=True
        )
        self.encoder_norm.weight.data.copy_(torch.ones(self.num_topics))
        self.encoder_norm.weight.requires_grad = False

        # decoder
        self.decoder = nn.Linear(in_features=self.num_topics, out_features=self.vocab_size)
        self.decoder_norm = nn.BatchNorm1d(
            num_features=self.vocab_size, eps=0.001, momentum=0.001, affine=True
        )
        self.decoder_norm.weight.data.copy_(torch.ones(self.vocab_size))
        self.decoder_norm.weight.requires_grad = False

        # save hyperparameters
        self.save_hyperparameters()

    def objective(self, x, x_recon, alpha):
        recon = -torch.sum(x * x_recon, dim=1).mean()
        prior = Dirichlet(
            torch.ones(self.num_topics, device=x.device) * self.alpha / self.num_topics
        )
        posterior = Dirichlet(alpha)
        kl = torch.distributions.kl.kl_divergence(posterior, prior).mean()
        warm_up_coef = min(1.0, (self.current_epoch + 1) / self.warm_up_period)
        weighted_kl = self.beta * warm_up_coef * kl
        return recon, weighted_kl, kl

    def forward(self, x, use_mean=False):
        alpha = F.softplus(self.encoder_norm(self.encoder(x)))
        alpha = torch.max(torch.tensor(0.00001, device=x.device), alpha)

        if use_mean:
            z = alpha / torch.sum(alpha, dim=1, keepdim=True)
        elif self.use_rsvi:
            z = rsvi(alpha)
        else:
            z = Dirichlet(alpha).rsample()

        x_recon = F.log_softmax(self.decoder_norm(self.decoder(z)), dim=1)
        return x_recon, alpha

    def predict_alphas(
        self, dataset: Dataset, batch_size: int, num_workers: int = 6
    ) -> Float[torch.Tensor, "num_docs num_topics"]:
        self.eval()
        dataloader = DataLoader(
            DVAEDataset(dataset, self.feature_key),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            persistent_workers=True,
        )
        alphas = []

        with torch.no_grad():
            for batch in dataloader:
                _, alpha = self(batch.float(), use_mean=True)
                alphas.append(alpha)

        alphas = torch.cat(alphas, dim=0)
        return alphas

    def training_step(self, batch, batch_idx):
        x = batch.float()
        x_recon, alpha = self(x, use_mean=False)
        recon, weighted_kl, kl = self.objective(x, x_recon, alpha)
        loss = recon + weighted_kl
        self.log_dict(
            {
                "train/loss": loss,
                "train/recon": recon,
                "train/weighted_kl": weighted_kl,
                "train/kl": kl,
            },
            prog_bar=True,
            logger=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        x = batch.float()
        x_recon, alpha = self(x, use_mean=True)
        recon, weighted_kl, kl = self.objective(x, x_recon, alpha)
        loss = recon + weighted_kl
        self.log_dict(
            {
                "val/loss": loss,
                "val/recon": recon,
                "val/weighted_kl": weighted_kl,
                "val/kl": kl,
            },
            prog_bar=True,
            logger=True,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), self.lr)
        return optimizer

    def fit_model(
        self,
        splits: dict[str, Dataset],
        use_rsvi=False,
        num_epochs=100,
        batch_size=1,
        lr=1e-3,
        warm_up_period=100,
        early_stopping_patience=30,
        early_stopping_min_delta=0.0,
        checkpoint_dir=None,
        run_name=None,
        wandb_project=None,
        device="auto",
        num_workers=6,
        seed=None,
    ):
        self.num_documents = len(splits["train"])
        self.use_rsvi = use_rsvi
        self.lr = lr
        self.warm_up_period = warm_up_period
        self.device_ = device

        data_module = DVAEDataModule(
            splits,
            self.feature_key,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        data_module.setup()
        use_checkpointing = checkpoint_dir is not None

        if run_name is None:
            run_name = generate_name()
        if wandb_project is not None:
            if wandb.run is not None:
                wandb.finish()
            self.logger_ = pl.loggers.WandbLogger(project=wandb_project, name=run_name)
            self.logger_.experiment.config.update(
                {
                    "use_rsvi": use_rsvi,
                    "num_epochs": num_epochs,
                    "batch_size": batch_size,
                    "lr": lr,
                    "warm_up_period": warm_up_period,
                    "early_stopping_patience": early_stopping_patience,
                    "early_stopping_min_delta": early_stopping_min_delta,
                    "seed": seed,
                }
            )
        else:
            self.logger_ = None

        callbacks = []
        monitor_metric = "val/recon" if data_module.valid_dataset else "train/loss"

        if early_stopping_patience is not None:
            early_stopping_callback = pl.callbacks.EarlyStopping(
                monitor=monitor_metric,
                min_delta=early_stopping_min_delta,
                patience=early_stopping_patience,
                mode="min",
            )
            callbacks.append(early_stopping_callback)

        if use_checkpointing:
            run_dir = Path(checkpoint_dir) / run_name
            if run_dir.exists():
                shutil.rmtree(run_dir)
            run_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_callback = pl.callbacks.ModelCheckpoint(
                monitor=monitor_metric,
                filename="best-checkpoint",
                save_top_k=1,
                mode="min",
                dirpath=run_dir,
            )
            callbacks.append(checkpoint_callback)

        if seed is not None:
            pl.seed_everything(seed)

        trainer = pl.Trainer(
            max_epochs=num_epochs,
            callbacks=callbacks,
            logger=self.logger_,
            accelerator=self.device_,
            enable_progress_bar=True,
            enable_checkpointing=use_checkpointing,
        )
        trainer.fit(self, datamodule=data_module)

    @classmethod
    def load_model(
        cls,
        checkpoint_dir: Union[str, Path],
        run_name: str,
        map_location: Optional[Union[str, torch.device]] = None,
    ) -> "DVAE":
        checkpoint_path = Path(checkpoint_dir) / run_name / "best-checkpoint.ckpt"

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

        model = cls.load_from_checkpoint(checkpoint_path, map_location=map_location)
        print(f"Model loaded successfully from {checkpoint_path}")
        return model
