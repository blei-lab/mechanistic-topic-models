import shutil
from pathlib import Path
from typing import Optional, Union

import lightning.pytorch as pl
import torch
import torch.nn.functional as F
import wandb
from jaxtyping import Float
from names_generator import generate_name
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset


class ETMDataset(Dataset):
    def __init__(self, dataset: Dataset, feature_key: str):
        self.dataset = dataset
        self.feature_key = feature_key

    def __getitem__(self, index: int):
        if self.feature_key is None:
            return self.dataset[index][0]
        else:
            return self.dataset[index][self.feature_key]

    def __len__(self) -> int:
        return len(self.dataset)


class ETMDocumentCompletionDataset(Dataset):
    def __init__(self, dataset_1: Dataset, dataset_2: Dataset):
        if len(dataset_1) != len(dataset_2):
            raise ValueError("Datasets must have the same length.")
        if dataset_1[0][0].shape[0] != dataset_2[0][0].shape[0]:
            raise ValueError("Datasets must have the same number of features.")

        self.dataset_1 = dataset_1
        self.dataset_2 = dataset_2

    def __getitem__(self, index: int):
        return self.dataset_1[index][0], self.dataset_2[index][0]

    def __len__(self) -> int:
        return len(self.dataset_1)


class ETMDataModule(pl.LightningDataModule):
    """LightningDataModule for the ETM model."""

    def __init__(
        self,
        splits: dict[str, Dataset],
        feature_key: Optional[str],
        use_document_completion_valid: bool = True,
        batch_size: int = 1,
        num_workers: int = 6,
        persistent_workers: bool = True,
        shuffle: bool = True,
    ):
        super().__init__()
        self.splits = splits
        self.feature_key = feature_key
        self.use_document_completion_valid = use_document_completion_valid
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.persistent_workers = persistent_workers
        self.shuffle = shuffle

    def setup(self, stage: Optional[str] = None):
        self.train_dataset = ETMDataset(self.splits["train"], self.feature_key)

        if self.use_document_completion_valid and "test_1" in self.splits:
            self.valid_dataset = ETMDocumentCompletionDataset(
                self.splits["test_1"], self.splits["test_2"]
            )
        elif not self.use_document_completion_valid and "test" in self.splits:
            self.valid_dataset = ETMDataset(self.splits["test"], self.feature_key)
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


class ETM(pl.LightningModule):
    def __init__(
        self,
        num_topics,
        vocab_size,
        t_hidden_size,
        rho_size,
        emsize,
        theta_act_type,
        embeddings=None,
        train_embeddings=True,
        enc_drop=0.0,
        bow_norm=True,
    ):
        super(ETM, self).__init__()
        ## define hyperparameters
        self.num_topics = num_topics
        self.vocab_size = vocab_size
        self.t_hidden_size = t_hidden_size
        self.rho_size = rho_size
        self.emsize = emsize
        self.theta_act_type = theta_act_type
        self.embeddings = embeddings
        self.train_embeddings = train_embeddings
        self.enc_drop = enc_drop
        self.bow_norm = bow_norm  # Whether to normalize the bag-of-words input to the encoder.
        self.feature_key = "bag_of_words" if self.train_embeddings else None
        self.save_hyperparameters()

        # These are set in the `fit_model` method.
        self.num_documents = None
        self.optimizer_type = None
        self.lr = None
        self.wdecay = None

        self.theta_act = self.get_activation(theta_act_type)
        self.t_drop = nn.Dropout(enc_drop)

        ## define the word embedding matrix \rho
        if train_embeddings:
            self.rho = nn.Linear(rho_size, vocab_size, bias=False)
        else:
            self.register_buffer("rho", embeddings.clone().float())

        ## define the matrix containing the topic embeddings
        self.alphas = nn.Linear(rho_size, num_topics, bias=False)

        ## define variational distribution for \theta_{1:D} via amortizartion
        self.q_theta = nn.Sequential(
            nn.Linear(vocab_size, t_hidden_size),
            self.theta_act,
            nn.Linear(t_hidden_size, t_hidden_size),
            self.theta_act,
        )
        self.mu_q_theta = nn.Linear(t_hidden_size, num_topics, bias=True)
        self.logsigma_q_theta = nn.Linear(t_hidden_size, num_topics, bias=True)

    def get_activation(self, act):
        if act == "tanh":
            act = nn.Tanh()
        elif act == "relu":
            act = nn.ReLU()
        elif act == "softplus":
            act = nn.Softplus()
        elif act == "rrelu":
            act = nn.RReLU()
        elif act == "leakyrelu":
            act = nn.LeakyReLU()
        elif act == "elu":
            act = nn.ELU()
        elif act == "selu":
            act = nn.SELU()
        elif act == "glu":
            act = nn.GLU()
        else:
            print("Defaulting to tanh activations...")
            act = nn.Tanh()
        return act

    def reparameterize(self, mu, logvar):
        """Returns a sample from a Gaussian distribution via reparameterization."""
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return eps.mul_(std).add_(mu)
        else:
            return mu

    def encode(self, bows):
        """Returns paramters of the variational distribution for \theta.

        input: bows
                batch of bag-of-words...tensor of shape bsz x V
        output: mu_theta, log_sigma_theta
        """
        q_theta = self.q_theta(bows)
        if self.enc_drop > 0:
            q_theta = self.t_drop(q_theta)
        mu_theta = self.mu_q_theta(q_theta)
        logsigma_theta = self.logsigma_q_theta(q_theta)
        kl_theta = (
            -0.5
            * torch.sum(
                1 + logsigma_theta - mu_theta.pow(2) - logsigma_theta.exp(), dim=-1
            ).mean()
        )
        return mu_theta, logsigma_theta, kl_theta

    def get_beta(self) -> Float[torch.Tensor, "num_topics vocab_size"]:
        """
        This generate the description as a defintion over words

        Returns:
            [type]: [description]
        """
        try:
            logit = self.alphas(self.rho.weight)  # torch.mm(self.rho, self.alphas)
        except AttributeError:
            logit = self.alphas(self.rho)
        beta = F.softmax(logit, dim=0).transpose(1, 0)  ## softmax over vocab dimension
        return beta

    def get_theta(self, normalized_bows):
        """
        getting the topic poportion for the document passed in the normalixe bow or tf-idf"""
        mu_theta, logsigma_theta, kld_theta = self.encode(normalized_bows)
        z = self.reparameterize(mu_theta, logsigma_theta)
        theta = F.softmax(z, dim=-1)
        return theta, kld_theta

    def decode(self, theta, beta):
        """compute the probability of topic given the document which is equal to theta^T ** B

        Args:
            theta ([type]): [description]
            beta ([type]): [description]

        Returns:
            [type]: [description]
        """
        res = torch.mm(theta, beta)
        almost_zeros = torch.full_like(res, 1e-6)
        results_without_zeros = res.add(almost_zeros)
        predictions = torch.log(results_without_zeros)
        return predictions

    def forward(self, bows, normalized_bows, theta=None, aggregate=True):
        ## get \theta
        if theta is None:
            theta, kld_theta = self.get_theta(normalized_bows)
        else:
            kld_theta = None

        ## get \beta
        beta = self.get_beta()

        ## get prediction loss
        preds = self.decode(theta, beta)
        recon_loss = -(preds * bows).sum(1)
        if aggregate:
            recon_loss = recon_loss.mean()
        return recon_loss, kld_theta

    def _normalize_bows(self, bows):
        if self.bow_norm:
            # Avoid division by zero.
            row_sum = bows.sum(dim=1, keepdim=True)
            normalized_bows = torch.where(row_sum == 0, bows, bows / row_sum)
        else:
            normalized_bows = bows
        return normalized_bows

    def training_step(self, bows, batch_idx) -> torch.Tensor:
        normalized_bows = self._normalize_bows(bows)
        recon_loss, kld_theta = self(bows, normalized_bows)
        loss = recon_loss + kld_theta

        self.log("train/loss", loss, on_step=False, on_epoch=True)
        self.log("train/elbo", -(recon_loss + kld_theta), on_step=False, on_epoch=True)
        self.log("train/recon_loss", recon_loss, on_step=False, on_epoch=True)
        self.log("train/kld_theta", kld_theta, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx) -> torch.Tensor:
        if self.use_document_completion_valid:
            batch_half_1, batch_half_2 = batch
            normalized_bows_1 = self._normalize_bows(batch_half_1)
            normalized_bows_2 = self._normalize_bows(batch_half_2)
            word_counts_2 = batch_half_2.sum(1)

            theta, _ = self.get_theta(normalized_bows_1)
            val_recon_loss, _ = self(
                batch_half_2, normalized_bows_2, theta=theta, aggregate=False
            )
            val_recon_loss = (val_recon_loss / (word_counts_2 + 1e-6)).mean()
        else:
            normalized_bows = self._normalize_bows(batch)
            word_counts = batch.sum(1)

            theta, _ = self.get_theta(normalized_bows)
            val_recon_loss, _ = self(batch, normalized_bows, theta=theta, aggregate=False)
            val_recon_loss = (val_recon_loss / (word_counts + 1e-6)).mean()

        val_ppl = torch.exp(val_recon_loss)
        self.log("val/recon_loss", val_recon_loss, on_step=False, on_epoch=True)
        self.log("val/ppl", val_ppl, on_step=False, on_epoch=True)
        return val_ppl

    def configure_optimizers(self):
        """
        Get the model default optimizer

        Args:
            sefl ([type]): [description]
        """
        if self.optimizer_type == "adam":
            optimizer = optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.wdecay)
        elif self.optimizer_type == "adagrad":
            optimizer = optim.Adagrad(self.parameters(), lr=self.lr, weight_decay=self.wdecay)
        elif self.optimizer_type == "adadelta":
            optimizer = optim.Adadelta(self.parameters(), lr=self.lr, weight_decay=self.wdecay)
        elif self.optimizer_type == "rmsprop":
            optimizer = optim.RMSprop(self.parameters(), lr=self.lr, weight_decay=self.wdecay)
        elif self.optimizer_type == "asgd":
            optimizer = optim.ASGD(
                self.parameters(), lr=self.lr, t0=0, lambd=0.0, weight_decay=self.wdecay
            )
        else:
            print("Defaulting to vanilla SGD")
            optimizer = optim.SGD(self.parameters(), lr=self.lr)

        return optimizer

    def predict_thetas(
        self, dataset: Dataset, batch_size: int
    ) -> Float[torch.Tensor, "num_docs num_topics"]:
        self.eval()
        data_module = ETMDataModule(
            {"train": dataset},
            self.feature_key,
            batch_size=batch_size,
            shuffle=False,
        )
        data_module.setup()
        thetas = []

        with torch.no_grad():
            for bows in data_module.train_dataloader():
                normalized_bows = self._normalize_bows(bows)
                theta, _ = self.get_theta(normalized_bows)
                thetas.append(theta)

        thetas = torch.cat(thetas, dim=0)
        return thetas

    def fit_model(
        self,
        splits: dict[str, Dataset],
        num_epochs=100,
        batch_size=1,
        optimizer_type="adam",
        lr=1e-3,
        wdecay=1.2e-6,
        use_document_completion_valid=True,
        early_stopping_patience=None,
        early_stopping_min_delta=0.0,
        checkpoint_dir=None,
        run_name=None,
        wandb_project=None,
        device="auto",
        num_workers=6,
        seed=None,
    ):
        self.num_documents = len(splits["train"])
        self.optimizer_type = optimizer_type
        self.lr = lr
        self.wdecay = wdecay
        self.use_document_completion_valid = use_document_completion_valid
        self.device_ = device

        data_module = ETMDataModule(
            splits,
            self.feature_key,
            use_document_completion_valid=use_document_completion_valid,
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
                    "num_epochs": num_epochs,
                    "batch_size": batch_size,
                    "optimizer_type": optimizer_type,
                    "lr": lr,
                    "wdecay": wdecay,
                    "use_document_completion_valid": use_document_completion_valid,
                    "early_stopping_patience": early_stopping_patience,
                    "early_stopping_min_delta": early_stopping_min_delta,
                    "seed": seed,
                }
            )
        else:
            self.logger_ = None

        callbacks = []
        monitor_metric = "train/loss" if data_module.valid_dataset is None else "val/ppl"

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
    ) -> "ETM":
        checkpoint_path = Path(checkpoint_dir) / run_name / "best-checkpoint.ckpt"

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

        model = cls.load_from_checkpoint(checkpoint_path, map_location=map_location)
        print(f"Model loaded successfully from {checkpoint_path}")
        return model
