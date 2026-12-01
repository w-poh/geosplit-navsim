<div align="center">
<h1>Don't Test Where You Trained: Geographic Overlap Inflates End-to-End Driving Scores</h1> 
<h3>A NAVSIMv1 geographically disjoint split</h3>
</div>
<p align="center">
    <!-- doc badges -->
    <a href="https://arxiv.org/abs/2611.28177">
        <img src='https://img.shields.io/badge/arXiv-Paper-red?logo=arxiv'>
    </a>
</p>


[NAVSIM](https://github.com/autonomousvision/navsim) is the standard benchmark in 
end-to-end autonomous driving and evaluates with the PDM score (PDMS). In NAVSIM's 
proposed split layout, large parts of the driving scenes are used simultaneously in the 
training, validation, and test sets. The maps show training (blue lines), validation (red lines), and test samples (green lines). The overlap of the test set with training samples is 
above 89%, while test and validation sets share over 80% of their locations. The details highlight roundabouts (a), drop-off zones (b), and busy intersections (c).

<p align="center">
  <img src="static/images/method_images/overlap_maps.jpg" width="810" />
</p>

Such a geographic overlap enables the model to memorize locations, street 
layouts, and even static objects to an extent that inflates the PDM score — which does not
even explicitly reflect the mapping capabilities of a model. The image below shows this 
on the example of the [Latent TransFuser](https://arxiv.org/abs/2205.15997). The model 
even recognizes a street that is clearly occluded from the cameras, although it has no dedicated memory. 

<p align="center">
  <img src="static/images/teaser_image/problematic.png" width="357" />
</p>

The geographic overlap leads to an overestimation of the real PDMS. Hence, we provide a 
novel **geographically disjoint split** of the NAVSIMv1 data that is distributed as shown below
(green = test, red = validation, blue = train). From the top in clockwise direction: Boston, Singapore, Las Vegas, Pittsburgh.

<p align="center">
  <img src="static/images/method_images/us-ma-boston.jpg" width="700" />
</p>
<p align="center">
  <img src="static/images/method_images/remaining_maps.jpg" width="700" />
</p>

The following tables yield the distributions of samples for both original and geosplit. 

| `split_variant` | train | val | test | test wrapper |
|---|---|---|---|---|
| `geosplit_v0` | 83,945 | 15,521 | 15,227 | `geosplit_v0/navtest_geo_v0` |
| `origsplit_explicit` | 85,109 | 18,179 | 12,146 | `origsplit_explicit/navtest_explicit` |

We have explicitly added the original split `origsplit_explicit` so users can check that their results with the original split match those of the unmodified devkit. The splits are designed for NAVSIMv1 (branch `v1.1`, `3e8291b`).

## Setup

This repository is an overlay for the NAVSIM devkit; it does not run on its own. The steps below follow the
official NAVSIM v1.1 install guide, [`docs/install.md`](https://github.com/autonomousvision/navsim/blob/v1.1/docs/install.md)
of the [`v1.1` branch](https://github.com/autonomousvision/navsim/tree/v1.1) (commit `3e8291b`), and only add the
geosplit-specific parts. After the setup, the workspace looks like this:

```
~/navsim_workspace
├── navsim               # NAVSIM devkit (v1.1), with this overlay copied in
├── geosplit_navsim_v1   # this repository
├── exp                  # experiment outputs ($NAVSIM_EXP_ROOT)
├── dataset              # downloaded data, layout from docs/install.md
│   ├── maps
│   ├── navsim_logs
│   │   ├── trainval
│   │   └── test
│   └── sensor_blobs
│       ├── trainval
│       └── test
└── dataset_links        # used as $OPENSCENE_DATA_ROOT
```

Structure:

```bash
mkdir -p ~/navsim_workspace && cd ~/navsim_workspace
git clone -b v1.1 https://github.com/autonomousvision/navsim.git
git clone https://github.com/w-poh/geosplit_navsim_v1.git
conda env create --name navsim -f navsim/environment.yml
conda activate navsim
pip install -e navsim
```

Download the data (check the
[nuPlan license](https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/LICENSE) before downloading): NAVSIM is built on [OpenScene](https://github.com/OpenDriveLab/OpenScene) and needs the nuPlan maps, logs (annotations and
ego states, `navsim_logs`), and the sensor data (camera and lidar, `sensor_blobs`). The scripts are in `navsim/download/`; the geosplit needs three of them because it draws scenes from both the `trainval` and the `test` logs:

```bash
cd navsim/download
./download_maps.sh      # nuPlan maps
./download_navtrain.sh  # trainval logs + the sensor data needed for navtrain
./download_test.sh      # test logs + sensor data
cd ../..

# Move the downloads into dataset/
mkdir -p dataset/navsim_logs dataset/sensor_blobs
mv navsim/download/maps dataset/
mv navsim/download/{trainval,test}_navsim_logs/* dataset/navsim_logs/
mv navsim/download/{trainval,test}_sensor_blobs/* dataset/sensor_blobs/
```

Copy the overlay: 

```bash
cp -rn geosplit_navsim_v1/overlay/. navsim/
```
NAVSIM expects every split to come from a single data folder (`data_split`), but the geosplit mixes `trainval` and `test` logs. `setup_navsim_links.py` creates `dataset_links/`, which mirrors `dataset/` with symlinks and adds a merged `all_splits/` folder. No data is copied:

```bash
python navsim/download/setup_navsim_links.py dataset dataset_links

# Set the environment variables, e.g. in ~/.bashrc.
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="$HOME/navsim_workspace/dataset/maps"
export NAVSIM_EXP_ROOT="$HOME/navsim_workspace/exp"
export NAVSIM_DEVKIT_ROOT="$HOME/navsim_workspace/navsim"
export OPENSCENE_DATA_ROOT="$HOME/navsim_workspace/dataset_links"
```

## Training

Do not pass `train_test_split=` to `run_training_split.py`; it would replace the train split. The script stops with `train and val split use different data_split`.

```bash
python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training_split.py \
    agent=transfuser_agent \
    experiment_name=transfuser_geosplit \
    +split_variant=geosplit_v0 \
    +train_data_uses_val_data=false
```

| Setting | Values |
|---|---|
| `+split_variant` | `geosplit_v0`, `origsplit_explicit` |
| `+train_data_uses_val_data` | `false`: train on train, validate on val. `true`: train on train + val, validate on val |

With `true`, the validation scenes are part of the training data, so validation metrics and the best checkpoint by validation are optimistic.

With `origsplit_explicit`, the original training
split can be reproduced.

## Feature cache (optional)

Cache train and val into the same folder, then train from it:

```bash
python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_dataset_caching.py \
    agent=transfuser_agent \
    experiment_name=caching \
    train_test_split=geosplit_v0/navtrain_geo_v0 \
    cache_path=$NAVSIM_EXP_ROOT/training_cache
python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_dataset_caching.py \
    agent=transfuser_agent \
    experiment_name=caching \
    train_test_split=geosplit_v0/navval_geo_v0 \
    cache_path=$NAVSIM_EXP_ROOT/training_cache
python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training_split.py \
    agent=transfuser_agent \
    experiment_name=transfuser_geosplit \
    +split_variant=geosplit_v0 \
    +train_data_uses_val_data=false \
    cache_path=$NAVSIM_EXP_ROOT/training_cache \
    use_cache_without_dataset=true \
    force_cache_computation=false
```

## Evaluation

Metric cache of the test split, then PDM score. Use one metric cache folder per test split. The metric cache loader reads only the first metadata file of a folder; a shared folder evaluates a subset.

```bash
python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_metric_caching.py \
    train_test_split=geosplit_v0/navtest_geo_v0 \
    cache.cache_path=$NAVSIM_EXP_ROOT/metric_cache_geosplit_v0
python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py \
    train_test_split=geosplit_v0/navtest_geo_v0 \
    metric_cache_path=$NAVSIM_EXP_ROOT/metric_cache_geosplit_v0 \
    agent=transfuser_agent \
    agent.checkpoint_path="'/path/to/epoch=99-step=1000.ckpt'" \
    worker=single_machine_thread_pool \
    experiment_name=transfuser_geosplit_eval
```

## Acknowledgements

This work drew inspiration from the nuScenes [geographical-splits](https://github.com/LiljaAdam/geographical-splits) of Lilja et al.; builds upon [NAVSIM](https://github.com/autonomousvision/navsim) / [nuPlan](https://github.com/motional/nuplan-devkit) / [OpenScene](https://github.com/OpenDriveLab/OpenScene) and used for initial evaluation  [DiffusionDrive](https://github.com/hustvl/DiffusionDrive]),
[LatentTransfuser](https://arxiv.org/abs/2205.15997),
[DrivoR](https://github.com/valeoai/DrivoR),
and [Ego-MLP](https://github.com/NVlabs/BEV-Planner).



## License

Code and configs are released under [Apache-2.0](LICENSE). `run_training_split.py` is adapted from
[NAVSIM](https://github.com/autonomousvision/navsim) (Apache-2.0).
The figures are our own visualizations, but they are rendered from nuPlan/OpenScene data (maps, logs,
and one camera image), and the split files reference nuPlan/OpenScene logs. Use of this data is subject
to the [nuPlan license](https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/LICENSE).
