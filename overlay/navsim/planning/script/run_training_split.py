# Adapted from NAVSIM (https://github.com/autonomousvision/navsim, branch v1.1),
# navsim/planning/script/run_training.py, licensed under Apache-2.0.
# Changes: separate train/val scene filters with the split_variant configs.

from typing import List, Tuple
from pathlib import Path
import logging

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import DataLoader
import pytorch_lightning as pl

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SceneFilter
from navsim.common.dataloader import SceneLoader
from navsim.planning.training.dataset import CacheOnlyDataset, Dataset
from navsim.planning.training.agent_lightning_module import AgentLightningModule

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/training"
CONFIG_NAME = "default_training"


class TokenCacheOnlyDataset(CacheOnlyDataset):
    def __init__(self, tokens: List[str], **kwargs):
        super().__init__(**kwargs)
        tokens = set(tokens)
        self._valid_cache_paths = {token: path for token, path in self._valid_cache_paths.items() if token in tokens}
        self.tokens = list(self._valid_cache_paths.keys())
        missing = len(tokens) - len(self.tokens)
        assert not missing, f"{missing} tokens are missing in {kwargs['cache_path']}, run run_dataset_caching.py for the train and the val split"


def build_scene_filters(cfg: DictConfig) -> Tuple[SceneFilter, SceneFilter]:
    assert cfg.train_test_split.data_split == cfg.val_test_split.data_split, "train and val split use different data_split"
    train_scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    val_scene_filter: SceneFilter = instantiate(cfg.val_test_split.scene_filter)
    assert not set(train_scene_filter.tokens) & set(val_scene_filter.tokens), "train and val split overlap"
    if cfg.train_data_uses_val_data:
        train_scene_filter.tokens = train_scene_filter.tokens + val_scene_filter.tokens
        train_scene_filter.log_names = list(dict.fromkeys(train_scene_filter.log_names + val_scene_filter.log_names))
    return train_scene_filter, val_scene_filter


def build_datasets(cfg: DictConfig, agent: AbstractAgent, scene_filters: Tuple[SceneFilter, SceneFilter]) -> Tuple[Dataset, Dataset]:
    datasets = []
    for scene_filter in scene_filters:
        scene_loader = SceneLoader(
            sensor_blobs_path=Path(cfg.sensor_blobs_path),
            data_path=Path(cfg.navsim_log_path),
            scene_filter=scene_filter,
            sensor_config=agent.get_sensor_config(),
        )
        datasets.append(
            Dataset(
                scene_loader=scene_loader,
                feature_builders=agent.get_feature_builders(),
                target_builders=agent.get_target_builders(),
                cache_path=cfg.cache_path,
                force_cache_computation=cfg.force_cache_computation,
            )
        )
    return tuple(datasets)


def build_cache_only_datasets(
    cfg: DictConfig, agent: AbstractAgent, scene_filters: Tuple[SceneFilter, SceneFilter]
) -> Tuple[TokenCacheOnlyDataset, TokenCacheOnlyDataset]:
    assert not cfg.force_cache_computation, "force_cache_computation must be False when using cached data without building SceneLoader"
    assert cfg.cache_path is not None, "cache_path must be provided when using cached data without building SceneLoader"
    return tuple(
        TokenCacheOnlyDataset(
            tokens=scene_filter.tokens,
            cache_path=cfg.cache_path,
            feature_builders=agent.get_feature_builders(),
            target_builders=agent.get_target_builders(),
            log_names=scene_filter.log_names,
        )
        for scene_filter in scene_filters
    )


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    pl.seed_everything(cfg.seed, workers=True)
    logger.info(f"Global Seed set to {cfg.seed}")
    logger.info(f"Path where all results are stored: {cfg.output_dir}")

    agent: AbstractAgent = instantiate(cfg.agent)
    lightning_module = AgentLightningModule(agent=agent)

    scene_filters = build_scene_filters(cfg)
    if cfg.use_cache_without_dataset:
        train_data, val_data = build_cache_only_datasets(cfg, agent, scene_filters)
    else:
        train_data, val_data = build_datasets(cfg, agent, scene_filters)

    train_dataloader = DataLoader(train_data, **cfg.dataloader.params, shuffle=True)
    val_dataloader = DataLoader(val_data, **cfg.dataloader.params, shuffle=False)
    logger.info(f"train_data_uses_val_data={cfg.train_data_uses_val_data}")
    logger.info("Num training samples: %d", len(train_data))
    logger.info("Num validation samples: %d", len(val_data))

    trainer = pl.Trainer(**cfg.trainer.params, callbacks=agent.get_training_callbacks())
    trainer.fit(
        model=lightning_module,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
    )


if __name__ == "__main__":
    main()
