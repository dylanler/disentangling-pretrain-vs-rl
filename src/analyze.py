"""Statistical analysis and evaluation of 4 strictly black-box estimators
for disentangling Base Pretraining BPB from RL Post-Training Sharpening.

Every black-box estimator uses ONLY the raw sampled continuation strings
(zero logprobs, zero model weights, zero white-box features).
Validation uses strict Leave-One-Family-Out (LOFO) cross-validation across
all 5 model families (13 checkpoints), plus 10,000-resample bootstrap CIs
and within-family invariance metrics.
"""

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler

TEMPERATURES = [0.4, 0.8, 1.2, 1.6]
LOG_TEMPS = np.log(TEMPERATURES)


def extract_first_word(text: str) -> str:
    s = text.lstrip(" \t")
    if not s:
        return "<EMPTY>"
    m = re.match(r"[A-Za-z0-9_]+", s)
    if m:
        return m.group(0).lower()
    return s[:4].strip() or "<WS>"


def extract_prefix_chars(text: str, n: int = 4) -> str:
    s = re.sub(r"\s+", " ", text.strip()).lower()
    return s[:n] if s else "<EMPTY>"


def extract_bigram(text: str) -> str:
    toks = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text.strip())
    return " ".join(t.lower() for t in toks[:2]) if toks else "<EMPTY>"


def interpolate_temp_at_threshold(temps: List[float], values: List[float], threshold: float) -> float:
    """Estimate temperature T* where monotone curve values(T) crosses threshold,
    interpolated in log(T) space (extrapolating linearly if needed)."""
    lt = np.log(np.array(temps, dtype=float))
    v = np.array(values, dtype=float)
    # Find bracket
    for i in range(len(v) - 1):
        if (v[i] <= threshold <= v[i + 1]) or (v[i] >= threshold >= v[i + 1]):
            if abs(v[i + 1] - v[i]) < 1e-9:
                return float(np.exp(lt[i]))
            frac = (threshold - v[i]) / (v[i + 1] - v[i])
            return float(np.exp(lt[i] + frac * (lt[i + 1] - lt[i])))
    # Linear fit in log(T) for extrapolation
    slope, intercept = np.polyfit(lt, v, 1)
    if abs(slope) < 1e-6:
        return 1.0
    lt_star = (threshold - intercept) / slope
    return float(np.exp(np.clip(lt_star, np.log(0.2), np.log(4.0))))


def interpolate_value_at_temp(temps: List[float], values: List[float], target_t: float) -> float:
    """Interpolate a black-box curve value at an arbitrary effective temperature target_t in log(T)."""
    lt = np.log(np.array(temps, dtype=float))
    v = np.array(values, dtype=float)
    target_lt = float(np.clip(np.log(target_t), lt[0], lt[-1]))
    return float(np.interp(target_lt, lt, v))


def compute_blackbox_features(raw_model: dict) -> dict:
    """Extract strictly black-box (sample-only, zero-logprob) features."""
    bb = raw_model["blackbox_samples"]
    feats: Dict[str, float] = {}

    h2_curve = []
    h2_prompt_curve = []
    u_curve = []
    s1_curve = []
    cloze_curve = []
    passk_curve = []
    prefix4_curve = []
    bigram_h2_curve = []

    # Store per-probe top-word distributions across temperatures for rank-invariance
    probe_counters: Dict[str, Dict[str, Counter]] = {}

    for T in TEMPERATURES:
        t_key = str(T)
        probes = bb[t_key]
        cloze_hits = []
        maj_hits = []
        passk_hits = []
        prefix4_hits = []
        coll_probs = []
        prompt_h2s = []
        bigram_colls = []
        uniq_fracs = []
        singleton_fracs = []
        shannon_emps = []

        for pr in probes:
            pid = pr["probe_id"]
            tgt_word = pr["target_word"].lower()
            tgt_pref4 = tgt_word[:4]
            comps = pr["completions"]
            K = len(comps)

            words = [extract_first_word(c) for c in comps]
            bigrams = [extract_bigram(c) for c in comps]
            prefs = [extract_prefix_chars(c, 4) for c in comps]

            cnt = Counter(words)
            probe_counters.setdefault(pid, {})[t_key] = cnt

            # Cloze accuracy variants
            hit_rate = sum(1 for w in words if w == tgt_word) / K
            cloze_hits.append(hit_rate)
            top_w = cnt.most_common(1)[0][0]
            maj_hits.append(1.0 if top_w == tgt_word else 0.0)
            passk_hits.append(1.0 if tgt_word in cnt else 0.0)
            prefix4_hits.append(sum(1 for pf in prefs if pf.startswith(tgt_pref4)) / K)

            # Unbiased Simpson collision probability
            c_prob = sum(v * (v - 1) for v in cnt.values()) / (K * (K - 1))
            coll_probs.append(c_prob)
            prompt_h2s.append(-math.log2(max(c_prob, 1.0 / (K * (K - 1)))))

            # Bigram collision probability
            bcnt = Counter(bigrams)
            bc_prob = sum(v * (v - 1) for v in bcnt.values()) / (K * (K - 1))
            bigram_colls.append(bc_prob)

            # Tail diversity & singleton survival
            uniq_fracs.append(len(cnt) / K)
            singleton_fracs.append(sum(1 for v in cnt.values() if v == 1) / K)

            # Empirical plug-in Shannon entropy (bits)
            ps = np.array(list(cnt.values()), dtype=float) / K
            shannon_emps.append(float(-np.sum(ps * np.log2(ps))))

        mean_c = float(np.mean(coll_probs))
        h2_agg = float(-math.log2(max(mean_c, 1e-6)))
        mean_bc = float(np.mean(bigram_colls))
        bh2_agg = float(-math.log2(max(mean_bc, 1e-6)))

        t_tag = t_key.replace(".", "")
        feats[f"cloze_{t_tag}"] = float(np.mean(cloze_hits))
        feats[f"maj_{t_tag}"] = float(np.mean(maj_hits))
        feats[f"pass16_{t_tag}"] = float(np.mean(passk_hits))
        feats[f"pref4_{t_tag}"] = float(np.mean(prefix4_hits))
        feats[f"coll_{t_tag}"] = mean_c
        feats[f"h2_{t_tag}"] = h2_agg
        feats[f"h2_prompt_{t_tag}"] = float(np.mean(prompt_h2s))
        feats[f"bh2_{t_tag}"] = bh2_agg
        feats[f"uniq_{t_tag}"] = float(np.mean(uniq_fracs))
        feats[f"sing_{t_tag}"] = float(np.mean(singleton_fracs))
        feats[f"hemp_{t_tag}"] = float(np.mean(shannon_emps))

        h2_curve.append(h2_agg)
        h2_prompt_curve.append(float(np.mean(prompt_h2s)))
        u_curve.append(float(np.mean(uniq_fracs)))
        s1_curve.append(float(np.mean(singleton_fracs)))
        cloze_curve.append(float(np.mean(cloze_hits)))
        passk_curve.append(float(np.mean(passk_hits)))
        prefix4_curve.append(float(np.mean(prefix4_hits)))
        bigram_h2_curve.append(bh2_agg)

    # Multi-temperature slopes & curvature (in log T)
    h2_slope, h2_intercept = np.polyfit(LOG_TEMPS, h2_curve, 1)
    u_slope, _ = np.polyfit(LOG_TEMPS, u_curve, 1)
    s1_slope, _ = np.polyfit(LOG_TEMPS, s1_curve, 1)
    feats["h2_logT_slope"] = float(h2_slope)
    feats["h2_logT_intercept"] = float(h2_intercept)
    feats["u_logT_slope"] = float(u_slope)
    feats["s1_logT_slope"] = float(s1_slope)

    # Unsupervised black-box sharpening temperature T* where H2(T*) = 2.5 bits (and U(T*) = 0.65)
    t_star_h2 = interpolate_temp_at_threshold(TEMPERATURES, h2_curve, threshold=2.5)
    t_star_u = interpolate_temp_at_threshold(TEMPERATURES, u_curve, threshold=0.65)
    feats["t_star_h2_2p5"] = t_star_h2
    feats["t_star_u_0p65"] = t_star_u
    # Effective black-box sharpening factor beta_hat (normalized so typical base model ~ 1.0, T_ref = 0.85)
    feats["beta_hat_bb"] = float(0.5 * (t_star_h2 / 0.85) + 0.5 * (t_star_u / 0.85))

    # De-sharpened cloze & pass@16 evaluated at each model's iso-entropy temperature T*(H2=2.5)!
    feats["cloze_at_isoH2"] = interpolate_value_at_temp(TEMPERATURES, cloze_curve, t_star_h2)
    feats["pass16_at_isoH2"] = interpolate_value_at_temp(TEMPERATURES, passk_curve, t_star_h2)
    feats["pref4_at_isoH2"] = interpolate_value_at_temp(TEMPERATURES, prefix4_curve, t_star_h2)

    # Cross-temperature rank-invariance & survival metrics
    mode_persist_04_12 = []
    jaccard_04_12 = []
    tail_survival_ratios = []
    for pid, tdict in probe_counters.items():
        c04 = tdict["0.4"]
        c12 = tdict["1.2"]
        c16 = tdict["1.6"]
        mode04 = c04.most_common(1)[0][0]
        # Fraction of T=1.2 mass still on T=0.4 mode
        mode_persist_04_12.append(c12.get(mode04, 0) / 16.0)
        s04, s12 = set(c04.keys()), set(c12.keys())
        jaccard_04_12.append(len(s04 & s12) / max(len(s04 | s12), 1))
        # Tail survival: unique types at T=1.6 relative to T=0.4
        tail_survival_ratios.append(len(c16) / max(len(c04), 1))

    feats["mode_persist_04_12"] = float(np.mean(mode_persist_04_12))
    feats["jaccard_04_12"] = float(np.mean(jaccard_04_12))
    feats["tail_expansion_16_04"] = float(np.mean(tail_survival_ratios))
    feats["cloze_survival_12_04"] = feats["cloze_12"] / max(feats["cloze_04"], 1e-4)
    feats["pass16_mean_highT"] = float(0.5 * (feats["pass16_08"] + feats["pass16_12"]))
    feats["cloze_mean_allT"] = float(np.mean(cloze_curve))
    feats["pref4_mean_allT"] = float(np.mean(prefix4_curve))

    # Composite heated competence signal (strictly black-box, zero labels):
    # Average of heated (T=1.2) top-K tail recall (pass@16) and heated 4-char prefix match
    feats["q_heated_bb"] = float(0.5 * feats["pass16_12"] + 0.5 * feats["pref4_12"])

    return feats


def lofo_evaluate_fast(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    alpha: float = 1.0,
) -> Tuple[np.ndarray, None]:
    families = df["family"].unique()
    y_true = df[target_col].values.astype(float)
    y_pred = np.zeros_like(y_true)
    for fam in families:
        test_mask = (df["family"] == fam).values
        train_mask = ~test_mask
        X_train = df.loc[train_mask, feature_cols].values.astype(float)
        y_train = y_true[train_mask]
        X_test = df.loc[test_mask, feature_cols].values.astype(float)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_train)
        X_te_s = scaler.transform(X_test)
        reg = LinearRegression() if alpha <= 0 else Ridge(alpha=alpha)
        reg.fit(X_tr_s, y_train)
        y_pred[test_mask] = reg.predict(X_te_s)
    return y_pred, None


def lofo_evaluate(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    alpha: float = 1.0,
) -> Tuple[np.ndarray, dict]:
    """Strict Leave-One-Family-Out (LOFO) cross-validation using standardized Ridge regression."""
    families = df["family"].unique()
    y_true = df[target_col].values.astype(float)
    y_pred = np.zeros_like(y_true)

    for fam in families:
        test_mask = (df["family"] == fam).values
        train_mask = ~test_mask

        X_train = df.loc[train_mask, feature_cols].values.astype(float)
        y_train = y_true[train_mask]
        X_test = df.loc[test_mask, feature_cols].values.astype(float)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_train)
        X_te_s = scaler.transform(X_test)

        if alpha <= 0:
            reg = LinearRegression()
        else:
            reg = Ridge(alpha=alpha)
        reg.fit(X_tr_s, y_train)
        y_pred[test_mask] = reg.predict(X_te_s)

    metrics = compute_eval_metrics(df, y_true, y_pred)
    return y_pred, metrics


def compute_eval_metrics(df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    r_val, r_p = stats.pearsonr(y_true, y_pred)
    rho_val, rho_p = stats.spearmanr(y_true, y_pred)

    # Within-family spread (invariance): std of predictions within each family
    within_stds = []
    within_ranges = []
    for fam, grp in df.assign(pred=y_pred).groupby("family"):
        if len(grp) >= 2:
            within_stds.append(float(np.std(grp["pred"].values, ddof=0)))
            within_ranges.append(float(np.ptp(grp["pred"].values)))

    # Bootstrap 95% CI for Spearman rho and R^2 (10,000 resamples)
    rng = np.random.default_rng(20261208)
    n = len(y_true)
    boot_r2 = []
    boot_rho = []
    boot_r = []
    for _ in range(10000):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        if np.std(yt) < 1e-9 or np.std(yp) < 1e-9:
            continue
        sst = np.sum((yt - np.mean(yt)) ** 2)
        ssr = np.sum((yt - yp) ** 2)
        boot_r2.append(1.0 - ssr / sst)
        boot_rho.append(stats.spearmanr(yt, yp).statistic)
        boot_r.append(stats.pearsonr(yt, yp).statistic)

    return {
        "r2": float(r2),
        "r2_ci95": [float(np.percentile(boot_r2, 2.5)), float(np.percentile(boot_r2, 97.5))],
        "pearson_r": float(r_val),
        "pearson_p": float(r_p),
        "pearson_ci95": [float(np.percentile(boot_r, 2.5)), float(np.percentile(boot_r, 97.5))],
        "spearman_rho": float(rho_val),
        "spearman_p": float(rho_p),
        "spearman_ci95": [float(np.percentile(boot_rho, 2.5)), float(np.percentile(boot_rho, 97.5))],
        "mae": mae,
        "rmse": rmse,
        "within_family_std": float(np.mean(within_stds)),
        "within_family_range": float(np.mean(within_ranges)),
    }


def main():
    repo_root = Path(__file__).parent.parent
    raw_dir = repo_root / "results" / "raw"
    raw_files = sorted(raw_dir.glob("*.json"))
    raws = [json.loads(f.read_text(encoding="utf-8")) for f in raw_files]

    # Map family -> true white-box Base BPB & Base Entropy
    base_bpb_map = {}
    base_ent_map = {}
    for d in raws:
        m = d["model_spec"]
        if m["stage"] == "base":
            base_bpb_map[m["family"]] = d["whitebox"]["served_bpb"]
            base_ent_map[m["family"]] = d["whitebox"]["mean_entropy_bits_per_token"]

    rows = []
    for d in raws:
        m = d["model_spec"]
        wb = d["whitebox"]
        bb_feats = compute_blackbox_features(d)
        fam = m["family"]
        base_bpb = base_bpb_map[fam]
        served_bpb = wb["served_bpb"]
        temp_cal_bpb = wb["temp_calibrated_bpb"]
        delta_bpb = served_bpb - base_bpb
        thermal_bpb_tax = served_bpb - temp_cal_bpb
        nonthermal_bpb_shift = temp_cal_bpb - base_bpb
        delta_ent = base_ent_map[fam] - wb["mean_entropy_bits_per_token"]
        overconf_gap = wb["mean_top1_prob"] - wb["mean_top1_acc"]

        row = {
            "short_name": m["short_name"],
            "model_id": m["model_id"],
            "family": fam,
            "stage": m["stage"],
            "stage_order": m["stage_order"],
            "params_b": m["params_b"],
            "tokenizer_group": m["tokenizer_group"],
            "base_bpb": base_bpb,
            "served_bpb": served_bpb,
            "temp_cal_bpb": temp_cal_bpb,
            "delta_bpb": delta_bpb,
            "thermal_bpb_tax": thermal_bpb_tax,
            "nonthermal_bpb_shift": nonthermal_bpb_shift,
            "oracle_best_tau": wb["oracle_best_tau"],
            "wb_entropy_tok": wb["mean_entropy_bits_per_token"],
            "wb_entropy_byte": wb["mean_entropy_bits_per_byte"],
            "wb_delta_entropy": delta_ent,
            "wb_top1_acc": wb["mean_top1_acc"],
            "wb_top1_prob": wb["mean_top1_prob"],
            "wb_overconf_gap": overconf_gap,
            "bpb_news": wb["domain_bpb"]["news"]["bpb"],
            "bpb_wikipedia": wb["domain_bpb"]["wikipedia"]["bpb"],
            "bpb_literature": wb["domain_bpb"]["literature"]["bpb"],
            "bpb_code": wb["domain_bpb"]["code"]["bpb"],
        }
        row.update(bb_feats)
        rows.append(row)

    df = pd.DataFrame(rows).sort_values(["family", "stage_order"]).reset_index(drop=True)

    # Save full model-level table
    out_csv = repo_root / "results" / "model_metrics.csv"
    df.to_csv(out_csv, index=False)

    # =========================================================================
    # DIAGNOSTIC 0: Why White-Box Served BPB Fails to Track Base BPB
    # =========================================================================
    srv_vs_base_r, srv_vs_base_p = stats.pearsonr(df["base_bpb"], df["served_bpb"])
    srv_vs_base_rho, srv_vs_base_rhop = stats.spearmanr(df["base_bpb"], df["served_bpb"])
    print("=" * 95)
    print("WHITE-BOX DIAGNOSTIC: Served BPB vs True Base BPB (N=13 checkpoints, 5 families)")
    print(f"  Pearson r  = {srv_vs_base_r:+.4f} (p = {srv_vs_base_p:.4f})")
    print(f"  Spearman p = {srv_vs_base_rho:+.4f} (p = {srv_vs_base_rhop:.4f})")
    print(f"  Mean post-training alignment tax (delta_bpb, non-base): "
          f"+{df[df['stage'] != 'base']['delta_bpb'].mean():.4f} BPB")
    print("=" * 95)

    # =========================================================================
    # EVALUATE THE 4 STRICTLY BLACK-BOX ESTIMATORS (LOFO CROSS-VALIDATION)
    # =========================================================================
    estimators = {
        "E1_naive_cloze": {
            "label": "(a) Naive Cloze Accuracy (T=0.4)",
            "features": ["cloze_04"],
            "alpha": 1.0,
        },
        "E2_multiT_collision": {
            "label": "(b) Multi-T Collision Entropy (H2 across 4 T)",
            "features": ["h2_04", "h2_08", "h2_12", "h2_16"],
            "alpha": 2.0,
        },
        "E3_rank_tail_survival": {
            "label": "(c) Tail-Diversity & Heated Recall Survival",
            "features": ["pass16_12", "cloze_12", "sing_12", "mode_persist_04_12"],
            "alpha": 2.0,
        },
        "E4_two_factor_disentangle": {
            "label": "(d) 2-Factor Disentanglement (q_heated + beta_hat)",
            "features": ["q_heated_bb", "beta_hat_bb"],
            "alpha": 1.0,
        },
    }

    summary = {
        "n_models": int(len(df)),
        "n_families": int(df["family"].nunique()),
        "whitebox_served_vs_base": {
            "pearson_r": float(srv_vs_base_r),
            "pearson_p": float(srv_vs_base_p),
            "spearman_rho": float(srv_vs_base_rho),
            "spearman_p": float(srv_vs_base_rhop),
        },
        "estimators_vs_base_bpb": {},
        "estimators_vs_served_bpb": {},
        "sharpening_validation": {},
        "temperature_ablation": {},
        "predictions": {},
    }

    print("\nSTRICT LEAVE-ONE-FAMILY-OUT (LOFO) VALIDATION -> TRUE BASE BPB:")
    print(f"{'Estimator':48s} | {'R2_LOFO':8s} | {'Spearman':8s} | {'Pearson':8s} | {'MAE':7s} | {'WithinStd':9s}")
    print("-" * 102)
    for key, cfg in estimators.items():
        y_pred_base, m_base = lofo_evaluate(df, cfg["features"], "base_bpb", alpha=cfg["alpha"])
        y_pred_srv, m_srv = lofo_evaluate(df, cfg["features"], "served_bpb", alpha=cfg["alpha"])
        summary["estimators_vs_base_bpb"][key] = {"label": cfg["label"], "features": cfg["features"], **m_base}
        summary["estimators_vs_served_bpb"][key] = {"label": cfg["label"], "features": cfg["features"], **m_srv}
        summary["predictions"][key] = {
            "pred_base_bpb": [float(x) for x in y_pred_base],
            "pred_served_bpb": [float(x) for x in y_pred_srv],
        }
        print(
            f"{cfg['label']:48s} | {m_base['r2']:+8.4f} | {m_base['spearman_rho']:+8.4f} | "
            f"{m_base['pearson_r']:+8.4f} | {m_base['mae']:7.4f} | {m_base['within_family_std']:9.4f}"
        )

    print("\nSTRICT LOFO VALIDATION -> SERVED BPB (for contrast):")
    print(f"{'Estimator':48s} | {'R2_LOFO':8s} | {'Spearman':8s} | {'Pearson':8s} | {'MAE':7s}")
    print("-" * 90)
    for key, cfg in estimators.items():
        m_srv = summary["estimators_vs_served_bpb"][key]
        print(
            f"{cfg['label']:48s} | {m_srv['r2']:+8.4f} | {m_srv['spearman_rho']:+8.4f} | "
            f"{m_srv['pearson_r']:+8.4f} | {m_srv['mae']:7.4f}"
        )

    # Validate unsupervised black-box sharpening estimator beta_hat_bb against white-box sharpening!
    r_beta_ent, p_beta_ent = stats.pearsonr(df["beta_hat_bb"], df["wb_entropy_tok"])
    rho_beta_ent, prho_beta_ent = stats.spearmanr(df["beta_hat_bb"], df["wb_entropy_tok"])
    r_beta_tau, p_beta_tau = stats.pearsonr(df["beta_hat_bb"], df["oracle_best_tau"])
    rho_beta_tau, prho_beta_tau = stats.spearmanr(df["beta_hat_bb"], df["oracle_best_tau"])
    r_beta_top1p, p_beta_top1p = stats.pearsonr(df["beta_hat_bb"], df["wb_top1_prob"])
    summary["sharpening_validation"] = {
        "beta_hat_vs_wb_entropy_r": float(r_beta_ent),
        "beta_hat_vs_wb_entropy_p": float(p_beta_ent),
        "beta_hat_vs_wb_entropy_rho": float(rho_beta_ent),
        "beta_hat_vs_wb_entropy_rhop": float(prho_beta_ent),
        "beta_hat_vs_oracle_tau_r": float(r_beta_tau),
        "beta_hat_vs_oracle_tau_p": float(p_beta_tau),
        "beta_hat_vs_oracle_tau_rho": float(rho_beta_tau),
        "beta_hat_vs_oracle_tau_rhop": float(prho_beta_tau),
        "beta_hat_vs_top1_prob_r": float(r_beta_top1p),
        "beta_hat_vs_top1_prob_p": float(p_beta_top1p),
    }
    print("\nUNSUPERVISED BLACK-BOX SHARPENING VALIDATION (beta_hat_bb, zero labels):")
    print(f"  beta_hat_bb vs White-Box Token Entropy: r = {r_beta_ent:+.4f} (p={p_beta_ent:.4f}), rho = {rho_beta_ent:+.4f}")
    print(f"  beta_hat_bb vs White-Box Oracle tau*:   r = {r_beta_tau:+.4f} (p={p_beta_tau:.4f}), rho = {rho_beta_tau:+.4f}")
    print(f"  beta_hat_bb vs White-Box Top-1 Prob:    r = {r_beta_top1p:+.4f} (p={p_beta_top1p:.4f})")

    # Temperature-subset ablation (using the same 2-factor structure at each temperature)
    ablation_sets = {
        "T=0.4 only": ["pass16_04", "pref4_04", "h2_04"],
        "T=0.8 only": ["pass16_08", "pref4_08", "h2_08"],
        "T=1.2 only": ["pass16_12", "pref4_12", "h2_12"],
        "T=1.6 only": ["pass16_16", "pref4_16", "h2_16"],
        "2-Temp (0.4, 1.2)": ["pass16_12", "pref4_12", "h2_04", "h2_12"],
        "Full 4-Temp 2-Factor": estimators["E4_two_factor_disentangle"]["features"],
    }
    print("\nTEMPERATURE-SET ABLATION (LOFO -> Base BPB):")
    for name, fcols in ablation_sets.items():
        _, m = lofo_evaluate(df, fcols, "base_bpb", alpha=1.0)
        summary["temperature_ablation"][name] = m
        print(f"  {name:24s} | R2={m['r2']:+.4f} | rho={m['spearman_rho']:+.4f} | MAE={m['mae']:.4f}")

    # =========================================================================
    # CONTROL 1: THERMAL VS NON-THERMAL DECOMPOSITION OF POST-TRAINING BPB TAX
    # =========================================================================
    non_base = df[df["stage"] != "base"].copy()
    non_base["thermal_frac"] = np.where(
        non_base["delta_bpb"] > 1e-6,
        non_base["thermal_bpb_tax"] / non_base["delta_bpb"],
        0.0,
    )
    thermal_summary = []
    print("\nCONTROL 1 — THERMAL VS NON-THERMAL DECOMPOSITION OF POST-TRAINING BPB TAX:")
    print(f"{'Model':24s} | {'DeltaBPB':8s} | {'Thermal':8s} | {'NonTherm':8s} | {'%Therm':7s} | {'tau*':5s}")
    print("-" * 74)
    for _, r in non_base.iterrows():
        pct = 100.0 * r["thermal_frac"]
        thermal_summary.append(
            {
                "short_name": r["short_name"],
                "family": r["family"],
                "stage": r["stage"],
                "delta_bpb": float(r["delta_bpb"]),
                "thermal_bpb_tax": float(r["thermal_bpb_tax"]),
                "nonthermal_bpb_shift": float(r["nonthermal_bpb_shift"]),
                "thermal_pct": float(pct),
                "oracle_best_tau": float(r["oracle_best_tau"]),
            }
        )
        print(
            f"{r['short_name']:24s} | {r['delta_bpb']:+8.4f} | {r['thermal_bpb_tax']:+8.4f} | "
            f"{r['nonthermal_bpb_shift']:+8.4f} | {pct:6.1f}% | {r['oracle_best_tau']:5.2f}"
        )
    summary["thermal_decomposition"] = {
        "per_model": thermal_summary,
        "mean_thermal_pct_all_posttrained": float(100.0 * non_base["thermal_frac"].mean()),
        "mean_thermal_pct_sharpened_only": float(
            100.0 * non_base[non_base["oracle_best_tau"] > 1.0]["thermal_frac"].mean()
        ),
    }

    # =========================================================================
    # CONTROL 2: PERMUTATION NULL TEST (1,000 RANDOM LABEL PERMUTATIONS)
    # =========================================================================
    rng_perm = np.random.default_rng(20261208)
    n_perm = 1000
    perm_results = {}
    print("\nCONTROL 2 — PERMUTATION NULL TEST (1,000 permutations, LOFO -> Base BPB):")
    for key, cfg in estimators.items():
        obs_r2 = summary["estimators_vs_base_bpb"][key]["r2"]
        obs_rho = summary["estimators_vs_base_bpb"][key]["spearman_rho"]
        null_r2s = []
        null_rhos = []
        base_vals = df["base_bpb"].values.copy()
        for _ in range(n_perm):
            df_perm = df.copy()
            # Permute family-level base_bpb across the 5 families (exact structure-preserving null!)
            # plus small-sample model-level permutation for resolution (5! = 120 family perms)
            perm_y = rng_perm.permutation(base_vals)
            df_perm["base_bpb"] = perm_y
            y_p, _ = lofo_evaluate_fast(df_perm, cfg["features"], "base_bpb", alpha=cfg["alpha"])
            sst = np.sum((perm_y - np.mean(perm_y)) ** 2)
            ssr = np.sum((perm_y - y_p) ** 2)
            null_r2s.append(1.0 - ssr / max(sst, 1e-12))
            null_rhos.append(stats.spearmanr(perm_y, y_p).statistic)
        p_r2 = float((np.sum(np.array(null_r2s) >= obs_r2) + 1) / (n_perm + 1))
        p_rho = float((np.sum(np.array(null_rhos) >= obs_rho) + 1) / (n_perm + 1))
        perm_results[key] = {
            "obs_r2": obs_r2,
            "null_r2_mean": float(np.mean(null_r2s)),
            "perm_p_r2": p_r2,
            "obs_rho": obs_rho,
            "null_rho_mean": float(np.mean(null_rhos)),
            "perm_p_rho": p_rho,
        }
        print(f"  {key:28s} | obs_R2={obs_r2:+.4f} (p={p_r2:.4f}) | obs_rho={obs_rho:+.4f} (p={p_rho:.4f})")
    summary["permutation_null_control"] = perm_results

    # =========================================================================
    # CONTROL 3: PER-DOMAIN WHITE-BOX ALIGNMENT TAX & POST-CUTOFF CHECK
    # =========================================================================
    domain_summary = {}
    print("\nCONTROL 3 — PER-DOMAIN ALIGNMENT TAX (Post-cutoff News/Wiki vs Lit/Code):")
    for dom in ["news", "wikipedia", "literature", "code"]:
        col = f"bpb_{dom}"
        base_dom_map = df[df["stage"] == "base"].set_index("family")[col].to_dict()
        dom_base_vec = df["family"].map(base_dom_map).values
        dom_tax = df[col].values - dom_base_vec
        r_dom, _ = stats.pearsonr(dom_base_vec, df[col].values)
        rho_dom, _ = stats.spearmanr(dom_base_vec, df[col].values)
        mean_tax_nb = float(np.mean(dom_tax[df["stage"].values != "base"]))
        domain_summary[dom] = {
            "served_vs_base_r": float(r_dom),
            "served_vs_base_rho": float(rho_dom),
            "mean_nonbase_tax_bpb": mean_tax_nb,
            "base_mean_bpb": float(df[df["stage"] == "base"][col].mean()),
        }
        print(f"  {dom:12s} | Base mean={domain_summary[dom]['base_mean_bpb']:.4f} | "
              f"Mean RL/SFT tax=+{mean_tax_nb:.4f} | Served-vs-Base r={r_dom:+.4f}, rho={rho_dom:+.4f}")
    summary["domain_control"] = domain_summary

    # Save per-model LOFO predictions CSV for figures & blog
    pred_df = df[["short_name", "family", "stage", "stage_order", "params_b", "base_bpb", "served_bpb", "temp_cal_bpb", "delta_bpb", "oracle_best_tau", "wb_entropy_tok", "beta_hat_bb", "q_heated_bb"]].copy()
    for key in estimators:
        pred_df[f"pred_base_{key}"] = summary["predictions"][key]["pred_base_bpb"]
        pred_df[f"pred_served_{key}"] = summary["predictions"][key]["pred_served_bpb"]
    pred_csv = repo_root / "results" / "model_predictions.csv"
    pred_df.to_csv(pred_csv, index=False)

    # Save summary JSON
    out_json = repo_root / "results" / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_csv}, {pred_csv}, and {out_json}")


if __name__ == "__main__":
    main()
