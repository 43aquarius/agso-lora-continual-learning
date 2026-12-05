"""Standalone Phase 2.5.1-R1 CPU Production Integration Prototype (DO NOT auto-copy into production)."""

from .m5_math import (
    EPS_FP32,
    EPS_FP64,
    U_FP32,
    SUBNORMAL_FP32,
    UNDERFLOW_FLOOR,
    DEFAULT_MARGIN_GAMMA,
    DEFAULT_MAX_MARGIN_ITERS,
    DEFAULT_MAX_MARGIN_SHIFT_RATIO,
    FactoredAnchor,
    FactoredAnchorBank,
    SubspaceBank,
    factored_inner_product,
    factored_frob_norm_qr,
    factored_fp32_cast_bound_from_G,
    solve_dual_qp_kkt_strict,
    postcheck_diag,
    factored_m5_solve_certified,
)
from .adamw_sync import (
    VALID_STRATEGIES,
    apply_adamw_state_strategy,
    compute_zero_grad_predicted_drift_fp32,
)
from .model_adapter import (
    is_mid_layer,
    build_tiny_qwen2_peft,
    build_tiny_llama_peft,
    discover_and_validate_peft_lora_pairs,
)
from .tx_manager import (
    FatalTransactionError,
    TransactionCoverageError,
    validate_transaction_coverage,
    MockStatefulGradScaler,
    M5TransactionalStepManager,
    fast_clone_obj,
    recursive_state_equal,
    is_state_all_finite,
)
from .checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    SYNTHETIC_OFFLINE_REVISION,
    MUTABLE_REVISION_NAMES,
    CheckpointCorruptionError,
    CheckpointIdentityError,
    is_immutable_hf_revision,
    validate_revision_string,
    canonicalize_model_config,
    extract_live_lora_config,
    compute_base_weight_fingerprint,
    get_checkpoint_schema,
    save_task_checkpoint,
    load_task_checkpoint,
    rebuild_and_verify_prev_b_snapshots,
)
from .trainer import (
    RecoverableStepAbort,
    NonFiniteLossAbort,
    PrototypeRunConfig,
    make_synthetic_tasks,
    run_single_task,
    run_full_prototype_experiment,
)
