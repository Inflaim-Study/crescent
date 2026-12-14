# SurvivEHR-SFT — Causal Transformer with index-token readout and matched rate heads
# Stage file executed in a shared namespace via run_comparator.py (not an importable module).


# --- Notebook cell 10 ---
import os
import math
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

assert "cfg" in globals() and "haz" in globals() and "K" in globals(), "Run setup Cells 1/2 first."
assert "train_loader" in globals() and "train_samples" in globals(), "Run canonical loader Cell 2 and dataloader Cell 4.5 first."
assert "EV_VOCAB_SIZE_MODEL" in globals() and "TYPE_VOCAB_SIZE_MODEL" in globals(), "Run canonical loader Cell 2 first."
assert "EV_PAD_ID" in globals() and "TYPE_PAD_ID" in globals(), "Run canonical loader Cell 2 first."
assert "N_GENDER_MODEL" in globals() and "N_ETHNICITY_MODEL" in globals() and "N_TOWNSEND_MODEL" in globals(), "Run canonical loader Cell 2 first."
assert "N_CONTINUOUS_STATIC" in globals(), "Run canonical loader Cell 2 first."
assert "RUN_DIR" in globals(), "Run Cell 1 first."

RUN_DIR = Path(RUN_DIR)
RUN_DIR.mkdir(parents=True, exist_ok=True)

MODEL_VARIANT = str(cfg.MODEL_VARIANT)
ARCHITECTURE_SOURCE = "survivehr_sft_causal_age_days_matched_rates_v1"
DEVICE = torch.device(getattr(cfg, "DEVICE", "cuda:0"))
if str(DEVICE) != "cuda:0" or torch.cuda.current_device() != 0:
    raise RuntimeError(
        f"Model cell requires cuda:0, resolved DEVICE={DEVICE}, "
        f"current_cuda_device={torch.cuda.current_device()}."
    )

D_MODEL = int(cfg.D_MODEL)
D_FF = int(cfg.D_FF)
N_HEADS = int(getattr(cfg, "N_HEADS", 16))
N_LAYERS = int(cfg.N_LAYERS)

D_STATIC = int(getattr(cfg, "D_STATIC", 32))
DROPOUT_ENCODER = float(getattr(cfg, "DROPOUT_ENCODER", 0.10))
DROPOUT_HAZARD = float(getattr(cfg, "DROPOUT_HAZARD", 0.10))
DROPOUT_DEATH = float(getattr(cfg, "DROPOUT_DEATH", 0.10))
HAZARD_HEAD_HIDDEN_DIM = int(getattr(cfg, "HAZARD_HEAD_HIDDEN_DIM", 128))
HAZARD_HEAD_LAYERS = int(getattr(cfg, "HAZARD_HEAD_LAYERS", 2))
DEATH_HEAD_HIDDEN_DIM = int(getattr(cfg, "DEATH_HEAD_HIDDEN_DIM", 128))
DEATH_HEAD_LAYERS = int(getattr(cfg, "DEATH_HEAD_LAYERS", 2))
RESIDUAL_INIT_STD = float(getattr(cfg, "RESIDUAL_INIT_STD", 1e-3))

STATIC_CONT_INPUT_LAYERNORM = bool(getattr(cfg, "STATIC_CONT_INPUT_LAYERNORM", False))
N_TIME_BINS = int(haz.N_BINS)
VOCAB_SIZE = int(EV_VOCAB_SIZE_MODEL)
TYPE_VOCAB_SIZE = int(TYPE_VOCAB_SIZE_MODEL)
N_GENDER = int(N_GENDER_MODEL)
N_ETHNICITY = int(N_ETHNICITY_MODEL)
N_TOWNSEND = int(N_TOWNSEND_MODEL)
N_CONT_STATIC = int(N_CONTINUOUS_STATIC)
PROB_EPS = float(getattr(cfg, "PROB_EPS", 1e-7))
RATE_EPS = float(getattr(cfg, "RATE_EPS", 1e-8))
LOG_RATE_MIN = float(getattr(cfg, "LOG_RATE_MIN", -18.0))
LOG_RATE_MAX = float(getattr(cfg, "LOG_RATE_MAX", 2.0))


if D_MODEL % N_HEADS != 0:
    raise ValueError("D_MODEL must be divisible by N_HEADS.")
class StaticCovariateEncoder(nn.Module):
    """
    Encodes categorical static covariates plus continuous static covariates.

    Output:
      static_vec: (B, D_MODEL)
    """

    def __init__(
        self,
        n_gender,
        n_ethnicity,
        n_townsend,
        n_continuous_static,
        d_model,
        d_static=32,
        dropout=0.10,
    ):
        super().__init__()

        self.n_continuous_static = int(n_continuous_static)
        self.d_static = int(d_static)
        self.d_model = int(d_model)

        self.gender_emb = nn.Embedding(int(n_gender), self.d_static)
        self.ethnicity_emb = nn.Embedding(int(n_ethnicity), self.d_static)
        self.townsend_emb = nn.Embedding(int(n_townsend), self.d_static)

        if self.n_continuous_static > 0:
            # REVISION: LayerNorm over [age_z, townsend_z, townsend_observed] normalises across three
            # different covariates, so (0,0,1), (-1,-1,1) and (-3,-3,1) all map to the same vector and
            # only one degree of freedom survives. The inputs are already standardised, so the norm is
            # dropped (set CRESCENT_STATIC_CONT_LAYERNORM=1 to restore the original behaviour).
            _cont_layers = []
            if STATIC_CONT_INPUT_LAYERNORM:
                _cont_layers.append(nn.LayerNorm(self.n_continuous_static))
            _cont_layers.extend([
                nn.Linear(self.n_continuous_static, self.d_static),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(self.d_static, self.d_static),
            ])
            self.cont_net = nn.Sequential(*_cont_layers)
        else:
            self.cont_net = None

        d_in = 4 * self.d_static

        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, self.d_model),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
        )

    def forward(
        self,
        gender_idx,
        ethnicity_idx,
        townsend_q,
        continuous_static=None,
    ):
        B = gender_idx.shape[0]
        device = gender_idx.device

        g = self.gender_emb(gender_idx.long())
        e = self.ethnicity_emb(ethnicity_idx.long())
        t = self.townsend_emb(townsend_q.long())

        if self.n_continuous_static > 0:
            if continuous_static is None:
                continuous_static = torch.zeros(
                    B,
                    self.n_continuous_static,
                    device=device,
                    dtype=torch.float32,
                )

            continuous_static = torch.nan_to_num(
                continuous_static.float(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            c = self.cont_net(continuous_static)
        else:
            c = torch.zeros(
                B,
                self.d_static,
                device=device,
                dtype=g.dtype,
            )

        return self.net(
            torch.cat(
                [
                    g,
                    e,
                    t,
                    c,
                ],
                dim=-1,
            )
        )


def estimate_train_global_log_rate_initializers(samples, n_conditions):
    """Train-only event / post-entry exposure MLEs for trainable intercepts."""
    Kloc = int(n_conditions)
    entry = float(cfg.ENTRY_DELAY_MONTHS)
    eps = ENTRY_TIME_EPS_MONTHS
    max_horizon = float(haz.MAX_HORIZON_MONTHS)
    condition_events = np.zeros(Kloc, dtype=np.float64)
    condition_exposure = np.zeros(Kloc, dtype=np.float64)
    death_events = 0.0
    death_exposure = 0.0
    for row in samples.itertuples(index=False):
        raw_censor = float(row.C_months)
        censor = float(np.clip(raw_censor, 0.0, max_horizon))
        active = np.asarray(row.cr_at_risk, dtype=float) > 0.5
        types = np.asarray(row.cr_event_type, dtype=np.int64)
        times = np.asarray(row.cr_event_time_months, dtype=np.float64)
        pair_event = np.isfinite(times) & np.isin(types, [int(cfg.CR_TARGET_CONDITION), int(cfg.CR_TARGET_DEATH)])
        eligible = active & np.isfinite(raw_censor) & (censor > entry + eps) & (~(pair_event & (times <= entry + eps)))
        observed_pair = eligible & pair_event & (times > entry + eps) & (times <= censor + eps)
        stop = np.where(observed_pair, np.minimum(times, censor), censor)
        condition_exposure += np.where(eligible, np.maximum(stop - entry, 0.0), 0.0)
        condition_events += (observed_pair & (types == int(cfg.CR_TARGET_CONDITION))).astype(float)

        death_time = float(row.death_time_months)
        death_flag = int(row.death_observed_post_index) == 1 and np.isfinite(death_time)
        death_eligible = np.isfinite(raw_censor) and censor > entry + eps and not (death_flag and death_time <= entry + eps)
        death_observed = death_eligible and death_flag and entry + eps < death_time <= censor + eps
        death_stop = min(death_time, censor) if death_observed else censor
        death_exposure += max(death_stop - entry, 0.0) if death_eligible else 0.0
        death_events += float(death_observed)

    condition_log_rate = np.full(Kloc, float(cfg.CONDITION_BASELINE_FALLBACK_INITIAL_LOG_RATE), dtype=np.float64)
    estimable = (condition_events > 0.0) & (condition_exposure > 0.0)
    condition_log_rate[estimable] = np.log(np.clip(condition_events[estimable] / condition_exposure[estimable], np.exp(LOG_RATE_MIN), np.exp(LOG_RATE_MAX)))
    death_log_rate = float(cfg.DEATH_BASELINE_FALLBACK_INITIAL_LOG_RATE)
    if death_events > 0.0 and death_exposure > 0.0:
        death_log_rate = float(np.log(np.clip(death_events / death_exposure, np.exp(LOG_RATE_MIN), np.exp(LOG_RATE_MAX))))
    return {
        "condition_log_rate": condition_log_rate.astype(np.float32),
        "death_log_rate": np.float32(death_log_rate),
        "condition_events": condition_events, "condition_exposure_months": condition_exposure,
        "death_events": float(death_events), "death_exposure_months": float(death_exposure),
        "initialization_mode": "train_post_entry_mle", "entry_delay_months": entry,
    }


# Gadd et al. (2026), equations 4–6. Each event has a token-specific
# value direction. The prepared histories supply CRP as the numeric channel.
def fit_value_stats(train_dataset):
    values = []
    for i, (_, row) in enumerate(train_dataset.samples.iterrows()):
        history = _extract_genuine_prelandmark_history(row, train_dataset.split_name, i)
        seq = _select_recent_history_with_crp(history, train_dataset.full_sequence_max_events)
        x = seq["event_values"]
        observed = _crp_event_mask(seq["event_ids"], seq["event_type_ids"])
        values.extend(x[observed & (seq["event_value_masks"] >= 0.5) & np.isfinite(x)])
    if not values:
        return (0., 1.)
    x = np.asarray(values, dtype=np.float64)
    sd = float(x.std())
    return (float(x.mean()), sd if sd > 1e-8 else 1.)


class SurvivEHRSFT(nn.Module):
    """Causal SurvivEHR backbone with matched multi-condition and mortality rate heads."""
    def __init__(self, n_conditions, n_time_bins, initializers, value_stats):
        super().__init__()
        self.K, self.T = int(n_conditions), int(n_time_bins)
        self.static = StaticCovariateEncoder(N_GENDER, N_ETHNICITY, N_TOWNSEND,
                                            N_CONT_STATIC, D_MODEL, D_STATIC, DROPOUT_ENCODER)
        self.event = nn.Embedding(VOCAB_SIZE, D_MODEL, padding_idx=int(EV_PAD_ID))
        self.event_type = nn.Embedding(TYPE_VOCAB_SIZE, D_MODEL, padding_idx=int(TYPE_PAD_ID))
        self.value = nn.Embedding(VOCAB_SIZE, D_MODEL, padding_idx=int(EV_PAD_ID))
        self.register_buffer("value_stats", torch.tensor(value_stats, dtype=torch.float32))
        self.register_buffer("frequency", 10000.0 ** (-torch.arange(0, D_MODEL, 2).float() / D_MODEL))
        self.input_dropout = nn.Dropout(DROPOUT_ENCODER)
        # Self-attention only. Construct independent blocks to avoid cloned initial weights.
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(D_MODEL, N_HEADS, D_FF, DROPOUT_ENCODER,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(N_LAYERS)
        ])
        self.norm = nn.LayerNorm(D_MODEL)
        self.disease_head = nn.Sequential(nn.Linear(D_MODEL, HAZARD_HEAD_HIDDEN_DIM),
            nn.GELU(), nn.Dropout(DROPOUT_HAZARD), nn.Linear(HAZARD_HEAD_HIDDEN_DIM, self.K * self.T))
        self.death_head = nn.Sequential(nn.Linear(D_MODEL, DEATH_HEAD_HIDDEN_DIM),
            nn.GELU(), nn.Dropout(DROPOUT_DEATH), nn.Linear(DEATH_HEAD_HIDDEN_DIM, self.T))
        for head in (self.disease_head, self.death_head):
            nn.init.normal_(head[-1].weight, std=RESIDUAL_INIT_STD)
            nn.init.zeros_(head[-1].bias)
        self.condition_log_rate_intercept = nn.Parameter(torch.tensor(
            initializers["condition_log_rate"], dtype=torch.float32))
        self.death_log_rate_intercept = nn.Parameter(torch.tensor(
            float(initializers["death_log_rate"]), dtype=torch.float32))

    def encode(self, batch):
        ids = batch["event_ids"].long()
        types = batch["event_type_ids"].long()
        valid = batch["attn_mask"].bool()
        static = self.static(batch["gender_idx"], batch["ethnicity_idx"],
                             batch["townsend_q"], batch["continuous_static"])
        v = batch["event_values"].float()
        observed = (batch["event_value_masks"] > 0.5) & torch.isfinite(v) & valid
        z = torch.where(observed, (v - self.value_stats[0]) / self.value_stats[1], 0.)
        event = self.event(ids) + self.event_type(types)
        # The collator stores absolute age in months, including the landmark token.
        days = batch["event_times_months"].float() * (365.25 / 12.)
        phase = days.unsqueeze(-1) * self.frequency
        time = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)[..., :D_MODEL]
        x = static[:, None, :] + 0.5 * (event + self.value(ids) * z.unsqueeze(-1)) + time
        x = self.input_dropout(x)
        L = ids.size(1)
        future = torch.ones((L, L), device=ids.device, dtype=torch.bool).triu(1)
        for block in self.blocks:
            x = block(x, src_mask=future, src_key_padding_mask=~valid)
        return self.norm(x)

    def forward(self, batch):
        states = self.encode(batch)
        B = states.size(0)
        # Right padding follows the index token. The last column may be padding.
        landmark = states[torch.arange(B, device=states.device), batch["lengths"].long() - 1]
        residual = self.disease_head(landmark).reshape(B, self.K, self.T)
        condition_log_rate_unclamped = self.condition_log_rate_intercept.view(1, self.K, 1) + residual
        death_log_rate_unclamped = self.death_log_rate_intercept + self.death_head(landmark)
        death_log_rate = death_log_rate_unclamped.clamp(LOG_RATE_MIN, LOG_RATE_MAX)
        death_rate = torch.exp(death_log_rate).clamp_min(RATE_EPS)
        condition_log_rate = condition_log_rate_unclamped.clamp(
            LOG_RATE_MIN, LOG_RATE_MAX
        )
        condition_rate = torch.exp(condition_log_rate).clamp_min(RATE_EPS)

        bin_width = float(haz.BIN_WIDTH_MONTHS)
        p_cond_given_alive = -torch.expm1(-condition_rate * bin_width)
        p_death = -torch.expm1(-death_rate * bin_width)
        death_rate_k = death_rate.unsqueeze(1).expand(-1, self.K, -1)
        total_rate = condition_rate + death_rate_k
        p_neither = torch.exp(-total_rate * bin_width)
        pair_failure = -torch.expm1(-total_rate * bin_width)
        p_condition = (condition_rate / total_rate.clamp_min(RATE_EPS)) * pair_failure
        p_death_k = (death_rate_k / total_rate.clamp_min(RATE_EPS)) * pair_failure
        p_sum = p_condition + p_death_k + p_neither

        return {
            "condition_logits": condition_log_rate,
            "death_logits": death_log_rate,
            "condition_rate": condition_rate,
            "death_rate": death_rate,
            "p_condition": p_condition,
            "p_death_k": p_death_k,
            "p_neither": p_neither,
            "p_death": p_death,
            "p_cond_given_alive": p_cond_given_alive,
            "p_sum": p_sum,
            "condition_residual": residual,
            "condition_log_rate_unclamped": condition_log_rate_unclamped,
            "death_log_rate_unclamped": death_log_rate_unclamped,
            "condition_log_rate_saturation_fraction": condition_log_rate_unclamped.ne(condition_log_rate).float().mean(),
            "death_log_rate_saturation_fraction": death_log_rate_unclamped.ne(death_log_rate).float().mean(),
        }


def conditional_window_cif_from_probs(p_condition, p_death_k, p_neither, start_bin, end_bin):
    T = p_condition.shape[-1]
    s = int(max(-1, min(int(start_bin), T - 1)))
    e = int(max(0, min(int(end_bin), T - 1)))
    if e <= s:
        z = torch.zeros_like(p_condition[:, :, 0])
        return {
            "window_cif_condition": z,
            "window_cif_death_k": z,
            "window_survival_end": torch.ones_like(z),
        }
    pc = p_condition[:, :, s + 1 : e + 1]
    pd = p_death_k[:, :, s + 1 : e + 1]
    pn = p_neither[:, :, s + 1 : e + 1]
    one = torch.ones_like(pn[:, :, :1])
    survival_before = torch.cat([one, torch.cumprod(pn[:, :, :-1], dim=-1)], dim=-1)
    return {
        "window_cif_condition": torch.sum(survival_before * pc, dim=-1),
        "window_cif_death_k": torch.sum(survival_before * pd, dim=-1),
        "window_survival_end": torch.prod(pn, dim=-1),
    }



SFT_CONFIG = dict(backbone="causal_self_attention", layers=N_LAYERS, heads=N_HEADS,
                  width=D_MODEL, feedforward=D_FF, age_encoding="sinusoidal_days",
                  value_encoding="train_standardised_token_direction",
                  readout="last_valid_landmark", pretrained=False)
value_stats = fit_value_stats(train_ds)
initializers = estimate_train_global_log_rate_initializers(train_samples, int(K))
model = SurvivEHRSFT(K, N_TIME_BINS, initializers, value_stats).to(DEVICE)

@torch.no_grad()
def check_model(batch):
    model.eval()
    b = {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in batch.items()}
    B = len(b["lengths"])
    assert (b["event_ids"][torch.arange(B, device=DEVICE), b["lengths"] - 1] == EV_CLS_ID).all()
    out = model(b)
    assert out["condition_rate"].shape == (B, K, N_TIME_BINS)
    assert out["death_rate"].shape == (B, N_TIME_BINS)
    assert (out["p_sum"] - 1).abs().max().item() < 1e-5
    for key in ("condition_rate", "death_rate"):
        assert torch.isfinite(out[key]).all() and (out[key] > 0).all()
    model.train()

check_model(next(iter(train_loader)))
model_meta = {
    "MODEL_VARIANT": MODEL_VARIANT,
    "primary_brier_estimator": "ipcw_horvitz_thompson_eligible_denominator",
    "architecture_source": ARCHITECTURE_SOURCE,
    "task_adapter": "canonical samples + exact post-entry piecewise-exponential rate likelihood",
    "delayed_entry_contract": delayed_entry_contract(),
    "dimensions": {
        "K": int(K), "N_TIME_BINS": int(N_TIME_BINS), "D_MODEL": D_MODEL,
        "D_FF": D_FF, "N_HEADS": N_HEADS, "N_LAYERS": N_LAYERS,
        "D_STATIC": D_STATIC, "N_CONT_STATIC": N_CONT_STATIC,
    },
    "architecture": SFT_CONFIG,
    "training_crp_mean_sd": list(value_stats),
    "train_post_entry_mle_initialization": {
        "condition_events": initializers["condition_events"].tolist(),
        "condition_exposure_months": initializers["condition_exposure_months"].tolist(),
        "death_events": float(initializers["death_events"]),
        "death_exposure_months": float(initializers["death_exposure_months"]),
    },
    "parameters": {
        "n_total": int(sum(p.numel() for p in model.parameters())),
        "n_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
    },
}
with open(RUN_DIR / "cell5_model_metadata_death_adjusted.json", "w") as f:
    json.dump(model_meta, f, indent=2, default=str)

print("SurvivEHR-SFT instantiated on locked task:")
print(json.dumps(model_meta["dimensions"], indent=2))
print("Total parameters:", f"{model_meta['parameters']['n_total']:,}")
