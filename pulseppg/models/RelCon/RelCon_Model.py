from pulseppg.models.Base_Model import Base_ModelClass, Base_ModelConfig
import numpy as np
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from pulseppg.utils.imports import import_model


class RelCon_ModelConfig(Base_ModelConfig):
    def __init__(
        self,
        motifdist_expconfig_key: str,
        withinuser_cands: int,
        tau=0.1,
        encoder_dims=...,
        **kwargs
    ):
        super().__init__(model_folder="RelCon", model_file="RelCon_Model", **kwargs)
        self.motifdist_expconfig_key = motifdist_expconfig_key
        self.withinuser_cands = withinuser_cands

        self.tau = tau
        self.encoder_dims = encoder_dims


class Model(Base_ModelClass):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.config.lr)
        self.scheduler = None  # Created in fit() after train_loader is available

        from pulseppg.experiments.configs.MotifDist_expconfigs import (
            allmotifdist_expconfigs,
        )

        motifdist_config = allmotifdist_expconfigs[self.config.motifdist_expconfig_key]

        motifdist_config.set_rundir(self.config.motifdist_expconfig_key)
        motifdist_config.set_device(self.config.device)
        self.motifdist = import_model(model_config=motifdist_config, reload_ckpt="best")
        self.motifdist.net = self.motifdist.net.cuda()

    def setup_dataloader(self, data_config, X, y, train: bool) -> torch.utils.data.DataLoader:
        dataset = RelCon_ValidCandFolders_Dataset(
            data_config,
            X,
            withinuser_cands=self.config.withinuser_cands,
        )
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=train,
            num_workers=4,  # Fixed for 16 vCPU servers
        )

        return loader

    def create_state_dict(self, epoch: int, test_loss) -> dict:
        state_dict = {
            "net": self.net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "test_loss": test_loss,
            "epoch": epoch,
        }

        return state_dict

    def fit(self):
        from pulseppg.utils.utils import printlog
        from torch.utils.tensorboard import SummaryWriter
        import os

        printlog(f"Begin Training {self.model_file}", self.run_dir)

        writer = SummaryWriter(log_dir=os.path.join(self.run_dir, "tb"))

        train_loader = self.setup_dataloader(
            data_config = self.config.data_config, X=self.train_data, y=self.train_labels, train=True
        )
        val_loader = self.setup_dataloader(
            data_config = self.config.data_config, X=self.val_data, y=self.val_labels, train=False
        )

        # Create per-epoch cosine annealing scheduler
        if self.scheduler is None:
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=self.config.epochs, eta_min=1e-6)

        train_loss_list, val_loss_list = [], []
        best_val_loss = np.inf

        start_epoch = 0
        if (self.resume_on) and (
            os.path.exists(os.path.join(self.run_dir, "checkpoint_latest.pkl"))
        ):
            state_dict = self.load(ckpt="latest", return_state_dict=True)
            self.optimizer.load_state_dict(state_dict["optimizer"])
            self.scheduler.load_state_dict(state_dict["scheduler"])
            start_epoch = state_dict["epoch"] + 1
            printlog(
                f"Resuming model from epoch {state_dict['epoch']}, with {self.epochs-start_epoch} additional epochs remaining for training",
                self.run_dir,
            )
            if os.path.exists(os.path.join(self.run_dir, "checkpoint_best.pkl")):
                best_state_dict = torch.load(
                    f"{self.run_dir}/checkpoint_best.pkl", map_location=self.device
                )
                best_val_loss = best_state_dict["test_loss"]
            else:
                best_val_loss = state_dict["test_loss"]

        for epoch in tqdm(range(start_epoch, self.epochs), desc=f"{self.run_dir} fit:"):
            train_loss, train_printouts = self.run_one_epoch(train_loader, train=True)
            train_loss_list.append(train_loss)

            val_loss, val_printouts = self.run_one_epoch(val_loader, train=False)
            val_loss_list.append(val_loss)

            self.scheduler.step()
            current_lr = self.scheduler.get_last_lr()[0]

            state_dict = self.create_state_dict(epoch, val_loss)
            if epoch % self.save_epochfreq == 0:
                torch.save(state_dict, f"{self.run_dir}/checkpoint_epoch{epoch}.pkl")
            if epoch == 0 or val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(state_dict, f"{self.run_dir}/checkpoint_best.pkl")
            torch.save(state_dict, f"{self.run_dir}/checkpoint_latest.pkl")

            printoutstring = (
                f"Epoch #{epoch}: Loss/Train={train_loss:5f} | Loss/Val={val_loss:5f} | LR={current_lr:.6f}"
            )
            writer.add_scalar("Loss/Train", train_loss, epoch)
            writer.add_scalar("Loss/Val", val_loss, epoch)
            writer.add_scalar("LR", current_lr, epoch)

            printlog(printoutstring, self.run_dir)

    def run_one_epoch(self, dataloader: torch.utils.data.DataLoader, train: bool):
        self.net.train(mode=train)
        self.optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            total_loss = 0

            for out_dict in tqdm(
                dataloader, desc="Training" if train else "Evaluating", leave=False
            ):
                anchor_signal = out_dict["signal"]  # (B, T, C)
                withinuser_cand_signals = out_dict["withinuser_cand_signals"]  # (B, N, T, C)

                bs, withinuser_candsetsize, length, ch = withinuser_cand_signals.shape
                num_dists = (bs - 1) + withinuser_candsetsize

                # Batch all distance computations, then process in chunks to avoid OOM
                anchors_batched = []
                candidates_batched = []

                # Rotation distances: compare anchor_i with anchor_(i+idx)
                for idx in range(1, bs):
                    rotated = torch.cat((anchor_signal[idx:], anchor_signal[:idx]), dim=0)
                    anchors_batched.append(anchor_signal)
                    candidates_batched.append(rotated)

                # Within-user candidate distances
                for idx in range(withinuser_candsetsize):
                    anchors_batched.append(anchor_signal)
                    candidates_batched.append(withinuser_cand_signals[:, idx])  # (B, T, C)

                anchors_batched = torch.stack(anchors_batched)   # (num_dists, B, T, C)
                candidates_batched = torch.stack(candidates_batched)

                # Process in chunks to balance GPU utilization and memory
                distances = self.motifdist.calc_distance_batched(
                    anchors_batched, candidates_batched, chunk_size=6
                )  # (num_dists, B)
                # Free large intermediate tensors
                del anchors_batched, candidates_batched
                _, sortedinds = torch.sort(distances, dim=0)
                del distances

                # this should be a BS x Channel output
                emb_ancs = self.net(
                    anchor_signal[:, :, self.config.encoder_dims].transpose(1, 2).cuda()
                )
                emb_withinuser_cands = self.net(
                    withinuser_cand_signals[:, :, :, self.config.encoder_dims]
                    .view(bs * withinuser_candsetsize, length, -1)
                    .transpose(1, 2)
                    .cuda()
                )
                emb_withinuser_cands = emb_withinuser_cands.view(
                    bs, withinuser_candsetsize, -1
                )

                loss = relative_contrastive_loss(
                    emb_ancs,
                    emb_withinuser_cands,
                    sortedinds=sortedinds,
                    tau=self.config.tau,
                )

                if train:
                    loss.backward()
                    self.optimizer.step()
                    self.optimizer.zero_grad()

                total_loss += loss.item()

            return total_loss, {}


def relative_contrastive_loss(emb_ancs, emb_withinuser_cands, sortedinds, tau=1):
    # sortedinds bels is length (BS-1)+Candsetsize x BS, bc it tells us ordering of the cand samples
    # sorted is ascending, such that most positive (smallest dist) is first
    # emb_ancs shape [BS, channels]
    # cands shape [BS, (BS-1)+candset_size, channels]
    bs, candset_size, channels = emb_withinuser_cands.shape

    loss = torch.zeros(bs, device=emb_ancs.device)
    for batch_idx in range(bs):
        emb_anc_idx = (
            emb_ancs[batch_idx, :].contiguous().view(1, -1)
        )  # shape [1, channels]

        # obtain candidate set of emb_ancs, and sort according to their distances to emb_ancs
        # following similar rotation of emb_ancs
        emb_cands_idx = torch.cat(
            (
                emb_ancs[batch_idx + 1 :, :],
                emb_ancs[:batch_idx, :],
                emb_withinuser_cands[batch_idx, :],
            ),
            dim=0,
        )
        # shape [(BS-1)+emb_withinuser_candset_size, channels]
        emb_cands_idx_revsorted = emb_cands_idx[
            torch.flip(sortedinds[:, batch_idx], dims=(0,))
        ]

        sim_revsorted = (
            F.cosine_similarity(emb_anc_idx, emb_cands_idx_revsorted, dim=1) / tau
        )
        exp_sim_revsorted = torch.exp(sim_revsorted)
        # softmax = e^(matrix - logaddexp(matrix)) = E^matrix / sumexp(matrix)
        # https://feedly.com/engineering/posts/tricks-of-the-trade-logsumexp
        cumsum_exp_sim_revsorted = torch.cumsum(exp_sim_revsorted, dim=0)

        # import pdb; pdb.set_trace()
        # check that last cumsum is equal to last noncumsum
        logsoftmax = sim_revsorted[1:] - torch.log(cumsum_exp_sim_revsorted[1:])
        loss_idx = -logsoftmax

        # import pdb; pdb.set_trace()
        # assert loss_idx[-1] == -F.log_softmax(sim_revsorted, dim=-1)[-1]

        loss[batch_idx] = torch.sum(loss_idx)

    return torch.mean(loss)


#################################################
import pathlib
from pulseppg.data.Base_Dataset import OnTheFly_FolderNpyDataset
from pulseppg.utils.datasets import filter_files_by_npy_count


class RelCon_ValidCandFolders_Dataset(OnTheFly_FolderNpyDataset):
    def __init__(self, data_config, path, withinuser_cands=5):
        "Initialization"
        super().__init__(data_config, path)
        self.filelist = filter_files_by_npy_count(self.filelist, withinuser_cands + 1)

        self.length = len(self.filelist)
        self.withinuser_cands = withinuser_cands

    def __getitem__(self, idx):
        "Generates one sample of data"
        out_dict = super().__getitem__(idx)
        filepath = out_dict["filepath"]

        parentfolder = pathlib.PosixPath(filepath).parents[0]
        signals_sameparent = set(pathlib.Path(parentfolder).rglob("*.npy"))
        signals_sameparent.remove(pathlib.Path(filepath))
        withinuser_cand_names = np.random.choice(
            list(signals_sameparent), size=self.withinuser_cands, replace=False
        )
        withinuser_cand_signals = []
        for name in withinuser_cand_names:
            withinuser_cand_signal = np.load(name).astype(np.float32)
            # Transpose if stored as (channels, time) -> (time, channels)
            if withinuser_cand_signal.ndim == 2 and withinuser_cand_signal.shape[0] < withinuser_cand_signal.shape[1]:
                withinuser_cand_signal = withinuser_cand_signal.T
            withinuser_cand_signals.append(withinuser_cand_signal)

        withinuser_cand_signals = np.stack(withinuser_cand_signals)
        out_dict["withinuser_cand_signals"] = withinuser_cand_signals

        return out_dict
