import React, { useMemo, useState } from "react";
import {
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  LineChart,
  Line,
  BarChart,
  Bar,
  Legend,
  Cell,
} from "recharts";
import {
  FlaskConical,
  Sliders,
  Layers,
  Thermometer,
  BarChart3,
  BookOpen,
  ArrowUpDown,
  Github,
  FileText,
} from "lucide-react";
import data from "./data/experimentData.json";

const FAMILY_COLORS = {
  "Qwen2.5-7B": "#0072B2",
  "OLMo2-7B": "#D55E00",
  "Qwen2.5-3B": "#009E73",
  "SmolLM2-1.7B": "#CC79A7",
  "Qwen2.5-1.5B": "#E69F00",
};

const STAGE_BADGE = {
  base: { label: "Base", cls: "bg-slate-100 text-slate-700 border-slate-200" },
  sft: { label: "SFT", cls: "bg-amber-50 text-amber-800 border-amber-200" },
  sft_rl: { label: "Instruct", cls: "bg-sky-50 text-sky-800 border-sky-200" },
  rlvr: { label: "RLVR", cls: "bg-orange-50 text-orange-800 border-orange-200" },
  reasoning_rl: {
    label: "R1-Distill",
    cls: "bg-rose-50 text-rose-800 border-rose-200",
  },
};

const ESTIMATOR_META = [
  {
    key: "E1_naive_cloze",
    predCol: "pred_base_E1_naive_cloze",
    short: "(a) Naive Cloze",
    desc: "Low-temperature (T=0.4) exact first-word cloze hit rate. Confounded when RL sharpening inflates mode probability.",
  },
  {
    key: "E2_multiT_collision",
    predCol: "pred_base_E2_multiT_collision",
    short: "(b) Multi-T Collision H₂",
    desc: "Unbiased Simpson / Rényi-2 collision entropy across T ∈ {0.4, 0.8, 1.2, 1.6}. Tightest within-family invariance (σ = 0.0071 BPB).",
  },
  {
    key: "E3_rank_tail_survival",
    predCol: "pred_base_E3_rank_tail_survival",
    short: "(c) Tail Survival",
    desc: "Rare-continuation survival (pass@16, singletons, mode persistence) under heated sampling T=1.2.",
  },
  {
    key: "E4_two_factor_disentangle",
    predCol: "pred_base_E4_two_factor_disentangle",
    short: "(d) 2-Factor Disentangle",
    desc: "Separates latent RL sharpening β̂ (from collision-curve shift) from heated base competence q_heated (pass@16 + 4-char prefix at T=1.2).",
  },
];

const TEMPS = [0.4, 0.8, 1.2, 1.6];

function MetricCard({ label, value, sub, accent = "text-slate-900" }) {
  return (
    <div className="rounded-xl border border-slate-200/90 bg-white p-4 shadow-sm">
      <div className="text-xs font-medium uppercase tracking-wider text-slate-500">
        {label}
      </div>
      <div className={`mt-1.5 font-mono text-2xl font-semibold ${accent}`}>
        {value}
      </div>
      <div className="mt-1 text-xs text-slate-600 leading-snug">{sub}</div>
    </div>
  );
}

export default function App() {
  const { models, summary } = data;

  const [selectedEst, setSelectedEst] = useState("E4_two_factor_disentangle");
  const [selectedFamily, setSelectedFamily] = useState("OLMo2-7B");
  const [activeTempIdx, setActiveTempIdx] = useState(2); // T = 1.2
  const [selectedDomain, setSelectedDomain] = useState("all");
  const [sortCol, setSortCol] = useState("base_bpb");
  const [sortAsc, setSortAsc] = useState(true);

  const activeTemp = TEMPS[activeTempIdx];
  const activeTempKey = String(activeTemp).replace(".", "");

  const estInfo = ESTIMATOR_META.find((e) => e.key === selectedEst);
  const estStatsBase = summary.estimators_vs_base_bpb[selectedEst];
  const estStatsSrv = summary.estimators_vs_served_bpb[selectedEst];
  const estPerm = summary.permutation_null_control[selectedEst];

  // Scatter data for Explorer 1
  const scatterData = useMemo(() => {
    return models.map((m) => ({
      name: m.short_name,
      family: m.family,
      stage: m.stage,
      base_bpb: Number(m.base_bpb.toFixed(4)),
      served_bpb: Number(m.served_bpb.toFixed(4)),
      pred_bpb: Number(m[estInfo.predCol].toFixed(4)),
      beta_hat: Number(m.beta_hat_bb.toFixed(3)),
      tau: m.oracle_best_tau,
    }));
  }, [models, estInfo]);

  // Multi-T collision curve data for Explorer 2
  const familyModels = useMemo(
    () =>
      models
        .filter((m) => m.family === selectedFamily)
        .sort((a, b) => a.stage_order - b.stage_order),
    [models, selectedFamily]
  );

  const collisionCurveData = useMemo(() => {
    return TEMPS.map((t) => {
      const tk = String(t).replace(".", "");
      const row = { temp: t, label: `T=${t}` };
      familyModels.forEach((m) => {
        row[m.short_name] = Number(m[`h2_${tk}`].toFixed(3));
      });
      return row;
    });
  }, [familyModels]);

  // Thermal vs non-thermal bar data
  const thermalData = useMemo(() => {
    const baseByFam = {};
    models.forEach((m) => {
      if (m.stage === "base") baseByFam[m.family] = m;
    });
    return models
      .filter((m) => m.stage !== "base")
      .map((m) => {
        const bm = baseByFam[m.family];
        const domDelta =
          selectedDomain === "all"
            ? m.delta_bpb
            : m[`bpb_${selectedDomain}`] - bm[`bpb_${selectedDomain}`];
        return {
          name: m.short_name.replace("-Instruct", "-Inst"),
          full_name: m.short_name,
          thermal: Number(m.thermal_bpb_tax.toFixed(4)),
          nonthermal: Number(m.nonthermal_bpb_shift.toFixed(4)),
          delta: Number(domDelta.toFixed(4)),
          thermal_pct:
            m.delta_bpb > 1e-6
              ? Math.round((100 * m.thermal_bpb_tax) / m.delta_bpb)
              : 0,
          tau: m.oracle_best_tau,
        };
      })
      .sort((a, b) => b.delta - a.delta);
  }, [models, selectedDomain]);

  // Temperature ablation data
  const ablationData = useMemo(() => {
    const keys = [
      "T=0.4 only",
      "T=0.8 only",
      "T=1.2 only",
      "T=1.6 only",
      "2-Temp (0.4, 1.2)",
      "Full 4-Temp 2-Factor",
    ];
    return keys.map((k) => ({
      name: k.replace(" only", "").replace("Full 4-Temp ", "4-Temp "),
      r2: Number(summary.temperature_ablation[k].r2.toFixed(3)),
      rho: Number(summary.temperature_ablation[k].spearman_rho.toFixed(3)),
      mae: Number(summary.temperature_ablation[k].mae.toFixed(4)),
    }));
  }, [summary]);

  // Sorted table
  const sortedModels = useMemo(() => {
    const copy = [...models];
    copy.sort((a, b) => {
      const av = a[sortCol];
      const bv = b[sortCol];
      return sortAsc ? av - bv : bv - av;
    });
    return copy;
  }, [models, sortCol, sortAsc]);

  const handleSort = (col) => {
    if (sortCol === col) setSortAsc(!sortAsc);
    else {
      setSortCol(col);
      setSortAsc(true);
    }
  };

  const families = [
    "OLMo2-7B",
    "Qwen2.5-7B",
    "Qwen2.5-1.5B",
    "Qwen2.5-3B",
    "SmolLM2-1.7B",
  ];

  return (
    <div className="min-h-screen bg-[#fbfbfa] text-slate-900">
      {/* Top Bar */}
      <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-[#fbfbfa]/90 backdrop-blur">
        <div className="mx-auto flex max-w-5xl items-center justify-between px-6 py-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-800">
            <FlaskConical className="h-4 w-4 text-[#0072B2]" />
            <span>Disentangling Pretrain vs. RL</span>
          </div>
          <nav className="hidden items-center gap-5 text-xs font-medium text-slate-600 sm:flex">
            <a href="#problem" className="hover:text-slate-950">
              Problem
            </a>
            <a href="#sandbox" className="hover:text-slate-950">
              Collision Sandbox
            </a>
            <a href="#estimators" className="hover:text-slate-950">
              4 Estimators
            </a>
            <a href="#mechanism" className="hover:text-slate-950">
              Thermal vs. Shift
            </a>
            <a href="#leaderboard" className="hover:text-slate-950">
              Leaderboard
            </a>
            <a
              href="https://github.com/dylanler/disentangling-pretrain-vs-rl"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 rounded-full border border-slate-300 bg-white px-2.5 py-1 text-slate-800 hover:bg-slate-50"
            >
              <Github className="h-3.5 w-3.5" /> Code
            </a>
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-5xl px-6 py-12">
        {/* Hero */}
        <section className="border-b border-slate-200 pb-10">
          <div className="inline-flex items-center gap-2 rounded-full border border-sky-200 bg-sky-50 px-3 py-1 text-xs font-medium text-sky-900">
            <span>Empirical Research Note · December 2026</span>
            <span>·</span>
            <span>13 Paired Checkpoints · 5 Families · 3 Tokenizers</span>
          </div>

          <h1 className="mt-5 font-serif text-4xl font-semibold leading-tight tracking-tight text-slate-950 sm:text-5xl">
            Black-Box Disentanglement of Base Pretraining BPB from RL
            Post-Training Sharpening
          </h1>

          <p className="mt-5 max-w-3xl text-lg leading-relaxed text-slate-700">
            Served bits-per-byte (BPB) fails to measure base pretraining quality
            once RLHF, RLVR, or reasoning distillation reshapes a model&apos;s
            output distribution (
            <span className="font-mono text-base text-rose-700">
              r = +0.23, p = 0.45
            </span>
            ). Using <strong>zero logprobs</strong> and only sampled text across
            four API temperatures, we show that a 2-factor estimator combining{" "}
            <em>heated tail-recall</em> (T = 1.2) and{" "}
            <em>multi-temperature collision-curve shift</em> recovers true base
            BPB out-of-family (
            <span className="font-mono text-base text-emerald-700">
              LOFO R² = +0.512, ρ = +0.773, p = 0.001
            </span>
            ) while simultaneously reading out white-box entropy collapse with
            zero labels (
            <span className="font-mono text-base text-sky-700">
              r = −0.806, p = 0.0009
            </span>
            ).
          </p>

          {/* Key Metric Cards */}
          <div className="mt-8 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <MetricCard
              label="Served vs. Base BPB"
              value="r = +0.23"
              sub="Non-significant (p=0.45); R1-Distill-7B ranks 12th/13 despite #1 base model."
              accent="text-rose-700"
            />
            <MetricCard
              label="2-Factor Black-Box LOFO"
              value="R² = +0.512"
              sub="Spearman ρ = +0.773 (perm p = 0.001), MAE = 0.0193 BPB across unseen families."
              accent="text-emerald-700"
            />
            <MetricCard
              label="Zero-Label Sharpening β̂"
              value="r = −0.806"
              sub="Collision-curve shift vs. white-box token entropy (p=0.0009); r=+0.796 vs. τ*."
              accent="text-[#0072B2]"
            />
            <MetricCard
              label="Non-Thermal RL Tax"
              value="69%–93%"
              sub="Optimal temperature scaling recovers only 7%–31% of ΔBPB; RL is not pure T-scaling."
              accent="text-amber-700"
            />
          </div>
        </section>

        {/* Section 1: Problem & First-Principles Framing */}
        <section id="problem" className="py-10 border-b border-slate-200">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#0072B2]">
            <BookOpen className="h-4 w-4" /> 1. The Measurement Paradox
          </div>
          <h2 className="mt-2 font-serif text-3xl font-semibold text-slate-950">
            Why Served Log-Loss and Naive Cloze Accuracy Both Break Under RL
          </h2>
          <div className="mt-4 grid gap-6 md:grid-cols-2 text-[15px] leading-relaxed text-slate-700">
            <p>
              Recent public pretraining benchmarks — including{" "}
              <strong>BPBench</strong> (Trelis, Dec 2026) and the{" "}
              <strong>Anpaure Pretraining Index (ANPI v2, Dec 2026)</strong> —
              highlight an acute observability gap: frontier labs rarely expose
              base checkpoints or full token log-probabilities. On our fresh
              200-passage multi-domain corpus (50 post-cutoff 2025–2026 Wikinews
              articles, 50 post-cutoff Wikipedia articles, 50 Wikisource
              literary passages, and 50 Python modules), post-training adds an
              average{" "}
              <span className="font-mono font-medium text-slate-900">
                +0.1355 BPB
              </span>{" "}
              tax, scrambling base rankings completely.
            </p>
            <p>
              Yet naive black-box cloze accuracy at low temperature (T = 0.4)
              breaks in the <em>opposite</em> direction. When{" "}
              <span className="font-mono text-xs bg-slate-100 px-1.5 py-0.5 rounded">
                OLMo2-7B-Base
              </span>{" "}
              undergoes SFT and RLVR, its white-box token entropy drops by{" "}
              <strong>−0.877 bits/token</strong> and its optimal temperature
              rises from τ* = 1.00 to <strong>1.30</strong>. That sharpening{" "}
              <em>doubles</em> its naive T = 0.4 cloze hit rate from{" "}
              <span className="font-mono">6.5% → 13.3%</span>, causing naive
              cloze to fail out-of-family validation (
              <span className="font-mono text-rose-700">
                LOFO R² = −0.035, p = 0.12
              </span>
              ).
            </p>
          </div>

          <div className="mt-6 rounded-xl border border-slate-200 bg-slate-50/80 p-5">
            <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              First-Principles Decomposition
            </div>
            <div className="mt-2 overflow-x-auto text-center text-lg text-slate-900 math-block">
              p<sub>served</sub>(y | x) ∝ p<sub>base</sub>(y | x)<sup>β</sup> ·
              exp(δ(y | x)), &nbsp;&nbsp;with&nbsp;&nbsp; ΔBPB = ΔBPB
              <sub>thermal</sub>(τ*) + ΔBPB<sub>non-thermal</sub>
            </div>
            <p className="mt-2 text-center text-xs text-slate-600">
              Sampling a black-box endpoint at controllable API temperature T
              yields p<sup>(T)</sup>(y | x) ∝ p<sub>base</sub>(y | x)
              <sup>β/T</sup> · exp(δ/T): sweeping T horizontally shifts the
              Rényi-2 collision curve H₂(T) by log β, while moderate heating (T
              = 1.2) restores rare-continuation survival.
            </p>
          </div>
        </section>

        {/* Section 2: Interactive Multi-T Collision Sandbox */}
        <section id="sandbox" className="py-10 border-b border-slate-200">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#0072B2]">
            <Thermometer className="h-4 w-4" /> 2. Interactive Collision &
            De-Sharpening Sandbox
          </div>
          <h2 className="mt-2 font-serif text-3xl font-semibold text-slate-950">
            Watch RL Sharpening Shift the Collision Curve Horizontally
          </h2>
          <p className="mt-2 max-w-3xl text-sm text-slate-600">
            Select a paired model family and scrub the API temperature slider.
            Notice how RLVR (
            <span className="font-mono text-xs">OLMo2-7B</span>) compresses H₂(T)
            downward, requiring a higher sampling temperature T* to reach the
            same 2.5-bit iso-entropy threshold — directly exposing β̂ with zero
            logprobs.
          </p>

          <div className="mt-6 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            {/* Controls */}
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-4">
              <div className="flex flex-wrap gap-2">
                {families.map((fam) => (
                  <button
                    key={fam}
                    onClick={() => setSelectedFamily(fam)}
                    className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                      selectedFamily === fam
                        ? "bg-slate-900 text-white shadow-sm"
                        : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                    }`}
                  >
                    {fam}
                  </button>
                ))}
              </div>
              <div className="flex items-center gap-3">
                <span className="text-xs font-medium text-slate-600">
                  Probe Temperature:
                </span>
                <input
                  type="range"
                  min={0}
                  max={3}
                  step={1}
                  value={activeTempIdx}
                  onChange={(e) => setActiveTempIdx(Number(e.target.value))}
                  className="w-28 accent-[#0072B2]"
                />
                <span className="rounded-md bg-sky-50 px-2 py-0.5 font-mono text-xs font-semibold text-sky-900 border border-sky-200">
                  T = {activeTemp.toFixed(1)}
                </span>
              </div>
            </div>

            <div className="mt-6 grid gap-6 lg:grid-cols-3">
              {/* Line Chart */}
              <div className="lg:col-span-2 h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart
                    data={collisionCurveData}
                    margin={{ top: 10, right: 20, left: 0, bottom: 5 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis
                      dataKey="label"
                      tick={{ fontSize: 12, fill: "#475569" }}
                    />
                    <YAxis
                      domain={[0, 7.8]}
                      tick={{ fontSize: 12, fill: "#475569" }}
                      label={{
                        value: "Rényi-2 H₂(T) [bits]",
                        angle: -90,
                        position: "insideLeft",
                        style: { fontSize: 11, fill: "#64748b" },
                      }}
                    />
                    <Tooltip
                      contentStyle={{
                        borderRadius: "10px",
                        borderColor: "#cbd5e1",
                        fontSize: "12px",
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: "12px" }} />
                    <ReferenceLine
                      y={2.5}
                      stroke="#64748b"
                      strokeDasharray="4 4"
                      label={{
                        value: "H₂ = 2.5 bits (T*)",
                        position: "insideTopLeft",
                        fill: "#475569",
                        fontSize: 11,
                      }}
                    />
                    <ReferenceLine
                      x={`T=${activeTemp}`}
                      stroke="#0072B2"
                      strokeWidth={1.5}
                      strokeOpacity={0.35}
                    />
                    {familyModels.map((m, idx) => (
                      <Line
                        key={m.short_name}
                        type="monotone"
                        dataKey={m.short_name}
                        stroke={
                          idx === 0
                            ? "#0f172a"
                            : idx === 1
                            ? "#0072B2"
                            : "#D55E00"
                        }
                        strokeWidth={idx === 2 ? 2.8 : 2.2}
                        strokeDasharray={
                          idx === 0 ? "" : idx === 1 ? "5 3" : "2 2"
                        }
                        dot={{ r: 4.5 }}
                        activeDot={{ r: 6.5 }}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>

              {/* Live Readout Panel at Active T */}
              <div className="flex flex-col justify-between gap-3 rounded-xl bg-slate-50 p-4 border border-slate-200/80">
                <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  {selectedFamily} @ T = {activeTemp.toFixed(1)}
                </div>
                <div className="space-y-2.5">
                  {familyModels.map((m) => {
                    const badge = STAGE_BADGE[m.stage];
                    return (
                      <div
                        key={m.short_name}
                        className="rounded-lg bg-white p-3 border border-slate-200/70"
                      >
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-semibold text-slate-900">
                            {m.short_name}
                          </span>
                          <span
                            className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${badge.cls}`}
                          >
                            {badge.label}
                          </span>
                        </div>
                        <div className="mt-2 grid grid-cols-3 gap-2 font-mono text-[11px] text-slate-700">
                          <div>
                            <div className="text-[10px] text-slate-400">
                              H₂(T)
                            </div>
                            {m[`h2_${activeTempKey}`].toFixed(2)}
                          </div>
                          <div>
                            <div className="text-[10px] text-slate-400">
                              pass@16
                            </div>
                            {(m[`pass16_${activeTempKey}`] * 100).toFixed(1)}%
                          </div>
                          <div>
                            <div className="text-[10px] text-slate-400">
                              β̂ / τ*
                            </div>
                            {m.beta_hat_bb.toFixed(2)} /{" "}
                            {m.oracle_best_tau.toFixed(2)}
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
                <div className="text-[11px] text-slate-500 leading-snug">
                  Shared true Base BPB:{" "}
                  <span className="font-mono font-semibold text-slate-800">
                    {familyModels[0]?.base_bpb.toFixed(4)}
                  </span>{" "}
                  bits/byte.
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Section 3: Interactive 4-Estimator LOFO Explorer */}
        <section id="estimators" className="py-10 border-b border-slate-200">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#0072B2]">
            <Sliders className="h-4 w-4" /> 3. Four Strictly Black-Box
            Estimators (LOFO Validation)
          </div>
          <h2 className="mt-2 font-serif text-3xl font-semibold text-slate-950">
            Leave-One-Family-Out Recovery: Base BPB vs. Served BPB
          </h2>
          <p className="mt-2 max-w-3xl text-sm text-slate-600">
            Every estimator is evaluated strictly out-of-family: trained on 4
            model families, tested on the unseen 5th family (zero logprobs, zero
            family leakage). Switch estimators below to inspect out-of-fold
            predictions against ground-truth Base BPB.
          </p>

          <div className="mt-6 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="flex flex-wrap gap-2 pb-4 border-b border-slate-100">
              {ESTIMATOR_META.map((e) => (
                <button
                  key={e.key}
                  onClick={() => setSelectedEst(e.key)}
                  className={`rounded-lg px-3.5 py-2 text-xs font-medium transition ${
                    selectedEst === e.key
                      ? "bg-[#0072B2] text-white shadow-sm"
                      : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                  }`}
                >
                  {e.short}
                </button>
              ))}
            </div>

            <div className="mt-5 grid gap-6 lg:grid-cols-3">
              <div className="lg:col-span-2 h-80">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart
                    margin={{ top: 12, right: 24, bottom: 20, left: 6 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis
                      type="number"
                      dataKey="base_bpb"
                      name="True Base BPB"
                      domain={[0.715, 0.84]}
                      tick={{ fontSize: 11 }}
                      label={{
                        value: "Ground-Truth White-Box Base BPB",
                        position: "insideBottom",
                        offset: -10,
                        style: { fontSize: 11, fill: "#475569" },
                      }}
                    />
                    <YAxis
                      type="number"
                      dataKey="pred_bpb"
                      name="Predicted Base BPB"
                      domain={[0.71, 0.85]}
                      tick={{ fontSize: 11 }}
                      label={{
                        value: "Black-Box LOFO Predicted Base BPB",
                        angle: -90,
                        position: "insideLeft",
                        style: { fontSize: 11, fill: "#475569" },
                      }}
                    />
                    <ReferenceLine
                      segment={[
                        { x: 0.715, y: 0.715 },
                        { x: 0.84, y: 0.84 },
                      ]}
                      stroke="#64748b"
                      strokeDasharray="5 5"
                    />
                    <Tooltip
                      cursor={{ strokeDasharray: "3 3" }}
                      content={({ active, payload }) => {
                        if (!active || !payload || !payload.length) return null;
                        const d = payload[0].payload;
                        return (
                          <div className="rounded-lg border border-slate-200 bg-white p-3 text-xs shadow-md">
                            <div className="font-semibold text-slate-900">
                              {d.name}
                            </div>
                            <div className="mt-1 space-y-0.5 font-mono text-[11px] text-slate-700">
                              <div>True Base BPB: {d.base_bpb.toFixed(4)}</div>
                              <div>
                                LOFO Predicted: {d.pred_bpb.toFixed(4)}
                              </div>
                              <div>
                                Served BPB: {d.served_bpb.toFixed(4)}
                              </div>
                              <div>
                                β̂ = {d.beta_hat.toFixed(3)} · τ* ={" "}
                                {d.tau.toFixed(2)}
                              </div>
                            </div>
                          </div>
                        );
                      }}
                    />
                    <Scatter data={scatterData} name="Models">
                      {scatterData.map((entry, i) => (
                        <Cell
                          key={i}
                          fill={FAMILY_COLORS[entry.family] || "#0072B2"}
                        />
                      ))}
                    </Scatter>
                  </ScatterChart>
                </ResponsiveContainer>
              </div>

              <div className="flex flex-col justify-between rounded-xl bg-slate-50 p-4 border border-slate-200/80">
                <div>
                  <div className="text-sm font-semibold text-slate-900">
                    {estInfo.short}
                  </div>
                  <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
                    {estInfo.desc}
                  </p>
                </div>

                <div className="mt-4 space-y-2 font-mono text-xs">
                  <div className="flex justify-between border-b border-slate-200 pb-1.5">
                    <span className="text-slate-500">LOFO R² (Base)</span>
                    <span className="font-semibold text-slate-900">
                      {estStatsBase.r2 >= 0 ? "+" : ""}
                      {estStatsBase.r2.toFixed(4)} (p={estPerm.perm_p_r2.toFixed(3)})
                    </span>
                  </div>
                  <div className="flex justify-between border-b border-slate-200 pb-1.5">
                    <span className="text-slate-500">Spearman ρ (Base)</span>
                    <span className="font-semibold text-emerald-700">
                      {estStatsBase.spearman_rho >= 0 ? "+" : ""}
                      {estStatsBase.spearman_rho.toFixed(4)}
                    </span>
                  </div>
                  <div className="flex justify-between border-b border-slate-200 pb-1.5">
                    <span className="text-slate-500">LOFO MAE (Base)</span>
                    <span className="font-semibold text-slate-900">
                      {estStatsBase.mae.toFixed(4)} BPB
                    </span>
                  </div>
                  <div className="flex justify-between border-b border-slate-200 pb-1.5">
                    <span className="text-slate-500">Within-Family σ</span>
                    <span className="font-semibold text-slate-900">
                      {estStatsBase.within_family_std.toFixed(4)} BPB
                    </span>
                  </div>
                  <div className="flex justify-between pt-1">
                    <span className="text-slate-500">Spearman ρ (Served)</span>
                    <span className="font-semibold text-rose-700">
                      {estStatsSrv.spearman_rho >= 0 ? "+" : ""}
                      {estStatsSrv.spearman_rho.toFixed(4)}
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Temperature Sweep Ablation */}
          <div className="mt-6 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="flex items-center justify-between flex-wrap gap-2">
              <div>
                <h3 className="font-serif text-xl font-semibold text-slate-900">
                  Temperature-Sweep Ablation: Why T = 1.2 Is the Physical Sweet
                  Spot
                </h3>
                <p className="text-xs text-slate-600 mt-0.5">
                  Heating probes to T = 1.2 matches the empirical RL sharpening
                  scale (τ* = 1.15–1.30), while T = 1.6 injects excessive
                  thermal noise.
                </p>
              </div>
            </div>
            <div className="mt-4 h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={ablationData}
                  margin={{ top: 10, right: 20, left: 0, bottom: 5 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                  <YAxis domain={[-0.55, 0.9]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: "12px" }} />
                  <ReferenceLine y={0} stroke="#334155" />
                  <Bar dataKey="r2" name="LOFO R² → Base BPB" fill="#0072B2" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="rho" name="LOFO Spearman ρ → Base BPB" fill="#E69F00" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </section>

        {/* Section 4: Thermal vs Non-Thermal Mechanism */}
        <section id="mechanism" className="py-10 border-b border-slate-200">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#0072B2]">
            <Layers className="h-4 w-4" /> 4. Refuting Pure-Temperature Folklore
          </div>
          <h2 className="mt-2 font-serif text-3xl font-semibold text-slate-950">
            69%–93% of the RL/Reasoning Alignment Tax Is Non-Thermal Shift
          </h2>
          <p className="mt-2 max-w-3xl text-sm text-slate-600">
            A common assumption (extrapolated from early RLHF calibration work)
            is that post-training mainly applies a scalar inverse-temperature
            sharpening. Optimizing an oracle temperature τ* over the exact
            white-box logits refutes this: even at optimal τ*, only{" "}
            <strong>7%–31%</strong> of ΔBPB is recoverable thermally.
          </p>

          <div className="mt-6 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-slate-100">
              <div className="text-xs font-semibold text-slate-700">
                Domain View:
              </div>
              <div className="flex flex-wrap gap-2">
                {[
                  ["all", "All 4 Domains (Thermal vs. Non-Thermal)"],
                  ["news", "News (2025–26)"],
                  ["wikipedia", "Wikipedia (2025–26)"],
                  ["literature", "Literature"],
                  ["code", "Code"],
                ].map(([k, lbl]) => (
                  <button
                    key={k}
                    onClick={() => setSelectedDomain(k)}
                    className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                      selectedDomain === k
                        ? "bg-slate-900 text-white"
                        : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-5 h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={thermalData}
                  layout="vertical"
                  margin={{ top: 5, right: 30, left: 45, bottom: 5 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" domain={[0, 0.5]} tick={{ fontSize: 11 }} />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={130}
                    tick={{ fontSize: 11 }}
                  />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: "12px" }} />
                  {selectedDomain === "all" ? (
                    <>
                      <Bar
                        dataKey="thermal"
                        stackId="a"
                        name="Thermal Tax (recoverable via τ*)"
                        fill="#0072B2"
                      />
                      <Bar
                        dataKey="nonthermal"
                        stackId="a"
                        name="Non-Thermal KL Shift"
                        fill="#D55E00"
                        radius={[0, 4, 4, 0]}
                      />
                    </>
                  ) : (
                    <Bar
                      dataKey="delta"
                      name={`ΔBPB on ${selectedDomain}`}
                      fill="#D55E00"
                      radius={[0, 4, 4, 0]}
                    />
                  )}
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </section>

        {/* Section 5: Publication Figures Gallery */}
        <section className="py-10 border-b border-slate-200">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#0072B2]">
            <BarChart3 className="h-4 w-4" /> 5. Publication Figures (300 DPI)
          </div>
          <h2 className="mt-2 font-serif text-3xl font-semibold text-slate-950">
            Complete Experimental Visuals
          </h2>
          <div className="mt-6 grid gap-6">
            {[
              {
                src: "/figures/fig1_main_disentanglement.png",
                cap: "Figure 1: White-box Served BPB fails under RL/reasoning post-training (r=+0.23), while our strictly black-box 2-factor estimator recovers true Base BPB out-of-family (LOFO R²=+0.512, ρ=+0.773, p=0.001).",
              },
              {
                src: "/figures/fig2_collision_sharpening.png",
                cap: "Figure 2: Multi-temperature Rényi-2 collision curves across paired Base → SFT → RLVR/R1-Distill triplets, and zero-label black-box β̂ vs. white-box next-token entropy (r=−0.806, p=0.0009).",
              },
              {
                src: "/figures/fig3_thermal_decomposition.png",
                cap: "Figure 3: Thermal vs. non-thermal decomposition of ΔBPB across all 8 post-trained checkpoints and per-domain alignment tax across News (2025–26), Wikipedia (2025–26), Literature, and Code.",
              },
              {
                src: "/figures/fig4_temperature_ablation_tradeoff.png",
                cap: "Figure 4: Temperature-sweep ablation demonstrating T=1.2 de-sharpening sweet spot, and accuracy-vs-invariance Pareto frontier comparing all 4 black-box estimators against Served BPB.",
              },
            ].map((f, i) => (
              <figure
                key={i}
                className="overflow-hidden rounded-2xl border border-slate-200 bg-white p-4 shadow-sm"
              >
                <img
                  src={f.src}
                  alt={f.cap}
                  className="w-full rounded-lg border border-slate-100"
                />
                <figcaption className="mt-3 text-xs leading-relaxed text-slate-600">
                  {f.cap}
                </figcaption>
              </figure>
            ))}
          </div>
        </section>

        {/* Section 6: Sortable Full Leaderboard */}
        <section id="leaderboard" className="py-10">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#0072B2]">
            <FileText className="h-4 w-4" /> 6. Full 13-Checkpoint Table
          </div>
          <h2 className="mt-2 font-serif text-3xl font-semibold text-slate-950">
            White-Box Ground Truth & Black-Box Disentanglement Estimates
          </h2>
          <p className="mt-1 text-xs text-slate-600">
            Click any column header to sort. All Base BPB predictions are strict
            leave-one-family-out (LOFO) out-of-fold values.
          </p>

          <div className="mt-5 overflow-x-auto rounded-2xl border border-slate-200 bg-white shadow-sm">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-[11px] uppercase tracking-wider text-slate-600">
                  <th className="px-4 py-3 font-semibold">Model</th>
                  <th className="px-3 py-3 font-semibold">Stage</th>
                  {[
                    ["base_bpb", "True Base BPB"],
                    ["served_bpb", "Served BPB"],
                    ["delta_bpb", "ΔBPB Tax"],
                    ["oracle_best_tau", "Oracle τ*"],
                    ["wb_entropy_tok", "WB H/tok"],
                    ["beta_hat_bb", "BB β̂"],
                    ["pred_base_E4_two_factor_disentangle", "E4 LOFO Pred"],
                  ].map(([col, lbl]) => (
                    <th
                      key={col}
                      onClick={() => handleSort(col)}
                      className="cursor-pointer select-none px-3 py-3 font-semibold hover:text-slate-950"
                    >
                      <span className="inline-flex items-center gap-1">
                        {lbl}
                        <ArrowUpDown className="h-3 w-3 opacity-50" />
                      </span>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono">
                {sortedModels.map((m) => {
                  const badge = STAGE_BADGE[m.stage];
                  const err =
                    m.pred_base_E4_two_factor_disentangle - m.base_bpb;
                  return (
                    <tr key={m.short_name} className="hover:bg-slate-50/80">
                      <td className="px-4 py-2.5 font-sans font-medium text-slate-900">
                        <span
                          className="mr-2 inline-block h-2.5 w-2.5 rounded-full"
                          style={{ background: FAMILY_COLORS[m.family] }}
                        />
                        {m.short_name}
                      </td>
                      <td className="px-3 py-2.5 font-sans">
                        <span
                          className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${badge.cls}`}
                        >
                          {badge.label}
                        </span>
                      </td>
                      <td className="px-3 py-2.5 font-semibold text-slate-900">
                        {m.base_bpb.toFixed(4)}
                      </td>
                      <td className="px-3 py-2.5 text-slate-700">
                        {m.served_bpb.toFixed(4)}
                      </td>
                      <td
                        className={`px-3 py-2.5 ${
                          m.delta_bpb > 0.1
                            ? "font-semibold text-rose-700"
                            : "text-slate-600"
                        }`}
                      >
                        +{m.delta_bpb.toFixed(4)}
                      </td>
                      <td className="px-3 py-2.5 text-slate-700">
                        {m.oracle_best_tau.toFixed(2)}
                      </td>
                      <td className="px-3 py-2.5 text-slate-700">
                        {m.wb_entropy_tok.toFixed(3)}
                      </td>
                      <td className="px-3 py-2.5 text-[#0072B2] font-semibold">
                        {m.beta_hat_bb.toFixed(3)}
                      </td>
                      <td className="px-3 py-2.5">
                        <span className="font-semibold text-emerald-700">
                          {m.pred_base_E4_two_factor_disentangle.toFixed(4)}
                        </span>
                        <span className="ml-1 text-[10px] text-slate-400">
                          ({err >= 0 ? "+" : ""}
                          {err.toFixed(3)})
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        {/* Footer */}
        <footer className="mt-10 border-t border-slate-200 pt-8 pb-12 text-xs text-slate-500 flex flex-wrap items-center justify-between gap-4">
          <div>
            Reproducible code, 200-passage fresh corpus, raw GPU outputs, and
            full LaTeX paper in{" "}
            <a
              href="https://github.com/dylanler/disentangling-pretrain-vs-rl"
              className="underline hover:text-slate-800"
            >
              dylanler/disentangling-pretrain-vs-rl
            </a>
            .
          </div>
          <div>
            Citing ANPI v2 (Dec 2026), BPBench (Trelis 2026), Yue et al. (2025),
            Apollo Research (2026), &amp; Ler (&ldquo;The Edge of Knowing&rdquo;).
          </div>
        </footer>
      </main>
    </div>
  );
}
