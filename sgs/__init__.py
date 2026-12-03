"""
Speculative Granularity Steering with Graphical Risk Control (SGS-GFST).
Anonymous double-blind research reference implementation.
"""

from .calibration import (
    build_sgs_recycling_graph,
    calibrate_sgs_gfst_unified,
    certifiable_silver_risk_ceiling,
    compute_min_sample_size,
    hoeffding_bentkus_pvalue,
    kl_bernoulli,
    prediction_powered_human_pvalue,
)
from .decoding import CLAUSE_DELIMS, speculative_granularity_decode
from .models import (
    EntailmentAndSupportHeads,
    EpistemicTriggerProbe,
    MultiGranularityEagleDraftHead,
    RMSNormFP32,
    SingleDraftDecoderLayer,
    compute_diagnostic_heads_loss,
    compute_sgs_draft_joint_loss,
    extract_top32_logit_stats,
)

__all__ = [
    "CLAUSE_DELIMS",
    "kl_bernoulli",
    "hoeffding_bentkus_pvalue",
    "prediction_powered_human_pvalue",
    "build_sgs_recycling_graph",
    "calibrate_sgs_gfst_unified",
    "compute_min_sample_size",
    "certifiable_silver_risk_ceiling",
    "speculative_granularity_decode",
    "RMSNormFP32",
    "extract_top32_logit_stats",
    "EpistemicTriggerProbe",
    "SingleDraftDecoderLayer",
    "MultiGranularityEagleDraftHead",
    "EntailmentAndSupportHeads",
    "compute_sgs_draft_joint_loss",
    "compute_diagnostic_heads_loss",
]
