import json
import math
from pathlib import Path

from cs336_scaling.analysis import (
    build_training_config_for_target,
    completed_runs_from_api_payload,
    fit_power_law,
    fit_scaling_from_completed_runs,
    load_completed_runs,
    load_isoflops_runs,
    non_embedding_params,
    non_embedding_params_from_training_config,
    quantize_train_tokens,
    select_architecture_for_params,
    select_compute_group_optima,
    select_isoflops_optima,
    training_compute_flops,
)
from cs336_scaling.analysis.isoflops import (
    IsoFLOPsRun,
    dataset_tokens_for_compute,
    fit_isoflops_scaling_law,
)
from cs336_scaling.training.model.config import BasicTransformerConfig
from cs336_scaling.training.optimizer import AdamWConfig
from cs336_scaling.training.training_config import TrainingConfig


FIXTURE_DIR = Path(__file__).parent / "fixtures"


def test_fit_power_law_recovers_known_relation():
    fit = fit_power_law([1.0, 4.0, 9.0, 16.0], [3.0, 6.0, 9.0, 12.0])

    assert math.isclose(fit.coefficient, 3.0, rel_tol=1e-12)
    assert math.isclose(fit.exponent, 0.5, rel_tol=1e-12)
    assert fit.rmse_log < 1e-12
    assert math.isclose(fit.predict(25.0), 15.0, rel_tol=1e-12)


def test_select_isoflops_optima_takes_lowest_loss_per_budget():
    runs = [
        IsoFLOPsRun(parameters=10, compute_budget=600, final_loss=3.0),
        IsoFLOPsRun(parameters=20, compute_budget=600, final_loss=2.0),
        IsoFLOPsRun(parameters=30, compute_budget=1200, final_loss=2.5),
    ]

    optima = select_isoflops_optima(runs)

    assert [(o.compute_budget, o.parameters, o.final_loss) for o in optima] == [
        (600, 20, 2.0),
        (1200, 30, 2.5),
    ]
    assert optima[0].dataset_tokens == 5.0


def test_isoflops_fit_on_assignment_data_predicts_positive_values():
    runs = load_isoflops_runs("data/isoflops_curves.json")
    optima = select_isoflops_optima(runs)
    scaling_law = fit_isoflops_scaling_law(optima)

    assert len(optima) == 9
    assert all(optimum.dataset_tokens > 0 for optimum in optima)
    assert scaling_law.predict_parameters(1e23) > max(
        optimum.parameters for optimum in optima
    )
    assert scaling_law.predict_dataset_tokens(1e23) > max(
        optimum.dataset_tokens for optimum in optima
    )
    assert scaling_law.predict_parameters(1e24) > scaling_law.predict_parameters(1e23)
    assert scaling_law.predict_dataset_tokens(1e24) > scaling_law.predict_dataset_tokens(
        1e23
    )


def test_dataset_tokens_for_compute_uses_chinchilla_formula():
    assert dataset_tokens_for_compute(6e18, 50_000_000) == 20_000_000_000


def test_training_config_for_target_is_valid_and_close_to_target():
    target_params = 350_000_000
    config = build_training_config_for_target(
        target_non_embedding_params=target_params,
        target_train_tokens=2_000_000_000,
        max_runtime_seconds=48 * 60 * 60,
    )

    params = non_embedding_params_from_training_config(config)
    assert abs(params - target_params) / target_params < 0.08
    assert config.total_train_tokens % config.tokens_per_optimizer_step == 0
    assert config.total_optimizer_steps % config.n_evals == 0
    assert config.architecture_config.hidden_size == (
        config.architecture_config.num_attention_heads
        * config.architecture_config.head_dim
    )


def test_architecture_selection_and_token_quantization():
    candidate = select_architecture_for_params(12 * 8 * 512**2)

    assert non_embedding_params(candidate.num_hidden_layers, candidate.hidden_size) > 0
    assert candidate.hidden_size % candidate.head_dim == 0
    assert candidate.intermediate_size >= candidate.hidden_size

    tokens = quantize_train_tokens(
        123_456_789,
        train_batch_size=128,
        n_evals=16,
    )
    assert tokens % (512 * 128 * 16) == 0


def test_completed_runs_from_api_payload_filters_to_completed():
    config = _small_training_config()
    payload = [
        {
            "experiment_id": 1,
            "training_config": config.model_dump(mode="json"),
            "status": {
                "status_type": "completed",
                "queued_at": "2026-01-01T00:00:00Z",
                "dispatched_at": "2026-01-01T00:00:01Z",
                "run_id": "run-1",
                "used_runtime_seconds": 10.0,
                "val_losses": [5.0, 4.0],
                "completed_at": "2026-01-01T00:00:11Z",
            },
        },
        {
            "experiment_id": 2,
            "training_config": config.model_dump(mode="json"),
            "status": {
                "status_type": "queued",
                "queued_at": "2026-01-01T00:00:00Z",
            },
        },
    ]

    runs = completed_runs_from_api_payload(payload)

    assert len(runs) == 1
    assert runs[0].experiment_id == 1
    assert runs[0].final_loss == 4.0
    assert runs[0].compute_flops == training_compute_flops(
        non_embedding_params_from_training_config(config),
        config.total_train_tokens,
    )


def test_final_estimate_from_completed_run_fixture():
    runs = load_completed_runs(FIXTURE_DIR / "completed_scaling_runs.json")
    optima = select_compute_group_optima(runs)
    estimate = fit_scaling_from_completed_runs(
        runs,
        target_flops=9.6e18,
    )

    assert len(optima) == 4
    assert estimate.target_flops == 9.6e18
    assert estimate.predicted_non_embedding_params > 0
    assert estimate.predicted_train_tokens > 0
    assert estimate.predicted_loss > 0
    json.dumps(estimate.as_dict())


def _small_training_config() -> TrainingConfig:
    return TrainingConfig(
        architecture_config=BasicTransformerConfig(
            attention_bias=False,
            head_dim=64,
            hidden_size=256,
            intermediate_size=768,
            num_attention_heads=4,
            num_hidden_layers=4,
            num_key_value_heads=4,
            rms_norm_eps=1e-6,
            rope_theta=1_000_000,
            tie_word_embeddings=False,
            dtype="bfloat16",
            vocab_size=32_000,
        ),
        optimizer_config=AdamWConfig(),
        train_batch_size=128,
        val_batch_size=32,
        n_evals=16,
        total_train_tokens=16 * 512 * 128,
        max_runtime_seconds=30.0,
        model_seed=0,
    )
