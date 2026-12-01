# ruff: noqa: I001 — lightgbm must stay before pandas/numpy.
# LightGBM 4.7.0 on Windows segfaults in C-level set_label if pandas is
# imported before lightgbm (numpy 2.0 ABI issue). Pin the order at package
# import so every entry point gets lightgbm loaded first.
import lightgbm as _lightgbm  # noqa: F401

from sentinel_ml.ensemble import (
    FixedWeightEnsemble,
    MetaLearnerEnsemble,
    build_meta_features,
    default_lgbm,
    default_rf,
    sweep_fixed_weights,
)
from sentinel_ml.eval_template import (
    DEFAULT_DATA_VERSION,
    SEED,
    USE_WANDB,
    WANDB_ENTITY,
    WANDB_PROJECT,
    evaluate_single,
    extract_model_params,
    find_train_twins,
    get_code_commit,
    get_data_metadata,
    get_top_features,
    get_wandb_init_kwargs,
    prep_xy,
    run_eval_template,
)
from sentinel_ml.train_and_compare import run_training_and_comparison

__all__ = [
    "DEFAULT_DATA_VERSION",
    "FixedWeightEnsemble",
    "MetaLearnerEnsemble",
    "SEED",
    "USE_WANDB",
    "WANDB_ENTITY",
    "WANDB_PROJECT",
    "build_meta_features",
    "default_lgbm",
    "default_rf",
    "evaluate_single",
    "extract_model_params",
    "find_train_twins",
    "get_code_commit",
    "get_data_metadata",
    "get_top_features",
    "get_wandb_init_kwargs",
    "prep_xy",
    "run_eval_template",
    "run_training_and_comparison",
    "sweep_fixed_weights",
]
