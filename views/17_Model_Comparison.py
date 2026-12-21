import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.markdown("## ⚖️ World Model Comparison Mode (Fairino FR10 Dec 2026 Benchmark)")
st.markdown(
    "Side-by-side comparison of the **4 world models benchmarked live on the Fairino FR10 + ZED 2** "
    "(`jepa_comparision_dec2026` branch, `config/deploy_config_fast.yaml` on RTX 4070 16GB), "
    "alongside reference baselines (**VILMA**, **OSVI-WM**, **Demo-JEPA**)."
)

# ---------------------------------------------------------------------------
# 1. Real Fairino FR10 + ZED 2 Live Benchmark (Dec 2026)
# ---------------------------------------------------------------------------
st.markdown("### 🏭 Fairino FR10 Live Lab Benchmark (`jepa_comparision_dec2026`)")
st.info(
    "All 4 models below were executed on the physical **Fairino FR10 + ZED 2** setup (`RTX 4070 16GB`) "
    "with `cem_steps=3, samples=32, rollout=2` (`config/deploy_config_fast.yaml`). "
    "Zero-shot `--pure_wm` on DROID checkpoints drifts due to camera-extrinsic / action-frame mismatch; "
    "hybrid ZED 3D extrinsic grounding (`Z >= 80.5 mm` floor) or FR10-trained `LeWorldModel` resolves this."
)

fr10_data = [
    {
        "Model": "LeWorldModel (lewm)",
        "Training / Weights": "Trained on 10 FR10 episodes (val_mse=0.02079)",
        "Encoder / Predictor": "Scratch ViT-Tiny/16 + 6L ARPredictor + SIGReg (10.96M)",
        "Live 1-Step Pred Error (L1)": 0.1021,
        "Pure-WM Pred Error (L1)": None,
        "Live Cycle Time (s)": 32.0,
        "Step Time (s/step)": 0.020,
        "Pure-WM Cycle Time (s)": None,
        "Notes": "Fastest (~20 ms/step) & lowest live prediction error; no external weights bundle needed.",
    },
    {
        "Model": "JEPA-WM (jepa_wm)",
        "Training / Weights": "Meta FAIR DROID pretrained (jepa_wm_droid)",
        "Encoder / Predictor": "DINOv3 ViT-L/16 (256x256) + 12L AdaLN",
        "Live 1-Step Pred Error (L1)": 0.162171,
        "Pure-WM Pred Error (L1)": 0.165059,
        "Live Cycle Time (s)": 200.0,
        "Step Time (s/step)": 6.67,
        "Pure-WM Cycle Time (s)": 116.0,
        "Notes": "Lowest 1-step prediction error among DROID models; strong hybrid closed-loop.",
    },
    {
        "Model": "V-JEPA 2 AC (vjepa2_ac)",
        "Training / Weights": "Meta FAIR DROID pretrained (vjepa2_ac_droid)",
        "Encoder / Predictor": "V-JEPA 2 ViT-G/16 1B (256x256) + 24L AC",
        "Live 1-Step Pred Error (L1)": 0.553948,
        "Pure-WM Pred Error (L1)": 0.541844,
        "Live Cycle Time (s)": 189.0,
        "Step Time (s/step)": 6.30,
        "Pure-WM Cycle Time (s)": 171.0,
        "Notes": "1B video backbone (~5.37 GB static / ~13.0 GB peak VRAM, num_frames=16 OOM fix).",
    },
    {
        "Model": "DINO-WM (dino_wm)",
        "Training / Weights": "Meta FAIR DROID pretrained (dino_wm_droid)",
        "Encoder / Predictor": "DINOv2 ViT-S/14 (224x224) + 6L ViT",
        "Live 1-Step Pred Error (L1)": 1.189450,
        "Pure-WM Pred Error (L1)": 1.110468,
        "Live Cycle Time (s)": 68.0,
        "Step Time (s/step)": 2.27,
        "Pure-WM Cycle Time (s)": 61.0,
        "Notes": "Fastest DROID baseline (~1m 08s per 30-step rollout).",
    },
]

df_fr10 = pd.DataFrame(fr10_data)

col_k1, col_k2, col_k3, col_k4 = st.columns(4)
with col_k1:
    st.metric("Lowest Live Error", "LeWorldModel", "0.1021 L1")
with col_k2:
    st.metric("Lowest DROID Error", "JEPA-WM", "0.1622 L1")
with col_k3:
    st.metric("Fastest Inference", "LeWorldModel", "~20 ms/step (~32s/cycle)")
with col_k4:
    st.metric("Fastest DROID Baseline", "DINO-WM", "1m 08s (30 steps)")

st.dataframe(
    df_fr10[
        [
            "Model",
            "Encoder / Predictor",
            "Training / Weights",
            "Live 1-Step Pred Error (L1)",
            "Pure-WM Pred Error (L1)",
            "Live Cycle Time (s)",
            "Step Time (s/step)",
            "Notes",
        ]
    ].set_index("Model"),
    use_container_width=True,
)

col_c1, col_c2 = st.columns(2)

with col_c1:
    fig_err = go.Figure()
    fig_err.add_trace(
        go.Bar(
            name="Live Closed-Loop (Side-View / FR10)",
            x=df_fr10["Model"],
            y=df_fr10["Live 1-Step Pred Error (L1)"],
            text=[f"{v:.4f}" for v in df_fr10["Live 1-Step Pred Error (L1)"]],
            textposition="auto",
            marker_color="#6366f1",
        )
    )
    pure_vals = [v if v is not None else 0.0 for v in df_fr10["Pure-WM Pred Error (L1)"]]
    pure_text = [f"{v:.4f}" if v is not None else "N/A" for v in df_fr10["Pure-WM Pred Error (L1)"]]
    fig_err.add_trace(
        go.Bar(
            name="Pure-WM (--pure_wm)",
            x=df_fr10["Model"],
            y=pure_vals,
            text=pure_text,
            textposition="auto",
            marker_color="#22c55e",
        )
    )
    fig_err.update_layout(
        barmode="group",
        title="📉 1-Step Latent Prediction Error on Fairino FR10 (Lower is Better)",
        yaxis_title="Mean L1 Prediction Error",
    )
    st.plotly_chart(fig_err, use_container_width=True)

with col_c2:
    fig_time = px.bar(
        df_fr10,
        x="Model",
        y="Live Cycle Time (s)",
        color="Model",
        title="⏱️ Total Rollout Cycle Time on FR10 (Seconds, Lower is Better)",
        text_auto=".1f",
    )
    fig_time.update_layout(showlegend=False, yaxis_title="Cycle Time (seconds)")
    st.plotly_chart(fig_time, use_container_width=True)

fig_tradeoff = px.scatter(
    df_fr10,
    x="Step Time (s/step)",
    y="Live 1-Step Pred Error (L1)",
    text="Model",
    color="Model",
    title="🎯 FR10 Speed vs. Prediction Fidelity (Bottom-Left = Faster & More Accurate)",
    labels={
        "Step Time (s/step)": "Per-Step Latency (seconds, Lower is Faster)",
        "Live 1-Step Pred Error (L1)": "Live 1-Step Pred Error (Lower is Better)",
    },
)
fig_tradeoff.update_traces(textposition="top center", marker=dict(size=16))
st.plotly_chart(fig_tradeoff, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# 2. Full Architecture & Baseline Reference Matrix
# ---------------------------------------------------------------------------
st.markdown("### 📐 Architecture & Capability Matrix (FR10 Models + Reference Baselines)")

all_models = [
    "LeWorldModel (lewm)",
    "JEPA-WM (jepa_wm)",
    "V-JEPA 2 AC (vjepa2_ac)",
    "DINO-WM (dino_wm)",
    "Demo-JEPA (Ref)",
    "OSVI-WM (Ref)",
    "VILMA Baseline (Ref)",
]
selected_compare_models = st.multiselect(
    "Select Models to Compare:",
    all_models,
    default=all_models,
)

model_data = {
    "Model Name": all_models,
    "Status / Evaluation": [
        "FR10 Live Tested (Dec 2026)",
        "FR10 Live Tested (Dec 2026)",
        "FR10 Live Tested (Dec 2026)",
        "FR10 Live Tested (Dec 2026)",
        "Reference (V-JEPA 2.1 Dreamer AC)",
        "Reference (Spatial Softmax)",
        "Reference (Classical 3D Tracking)",
    ],
    "Encoder": [
        "Scratch ViT-Tiny/16 (224x224)",
        "DINOv3 ViT-L/16 (256x256)",
        "V-JEPA 2 ViT-G/16 1B (256x256)",
        "DINOv2 ViT-S/14 (224x224)",
        "V-JEPA 2.1 ViT-Giant (256x256)",
        "ResNet-18 / ResNet-50",
        "YOLOv8x + MediaPipe 21-Hand",
    ],
    "Latent Representation": [
        "196 x 192 (SIGReg-regularized)",
        "256 x 1024 Patch Grid",
        "256 x 1408 Spatio-Temporal Tokens",
        "256 x 384 Patch Grid",
        "256 x 1408 Spatio-Temporal Tokens",
        "512 x 8 x 10 Spatial Maps",
        "3D Point Cloud + DMP",
    ],
    "Predictor / Dynamics": [
        "6-Layer ARPredictor (history=3)",
        "12-Layer AdaLN Predictor",
        "24-Layer Action-Conditioned Predictor",
        "6-Layer Action-Conditioned ViT",
        "Dreamer Cross-Attn + AC ViT",
        "Autoregressive Transformer",
        "Kinematic Velocity & GMM",
    ],
    "Planner / Control": [
        "CEM Latent MPC (7-DoF)",
        "CEM Latent MPC + ZED 3D Grounding",
        "CEM Latent MPC + ZED 3D Grounding",
        "CEM Latent MPC + ZED 3D Grounding",
        "Dreamer Subgoal + CEM MPC",
        "Attentive Pooling + MLP Head",
        "DMP Spring-Damper Waypoints",
    ],
    "FR10 Live Pred Error / Speed": [
        "0.1021 | ~20 ms/step (~32s/cycle)",
        "0.1622 | 3m 20s (30 steps)",
        "0.5539 | 3m 09s (30 steps)",
        "1.1895 | 1m 08s (30 steps)",
        "Reference baseline",
        "Reference baseline",
        "Reference baseline",
    ],
}

df_all = pd.DataFrame(model_data)
df_filtered = df_all[df_all["Model Name"].isin(selected_compare_models)] if selected_compare_models else df_all
st.dataframe(df_filtered.set_index("Model Name"), use_container_width=True)

st.divider()
st.markdown("### 🏗️ Key Takeaways for Lab Demo & Research Study")
st.markdown(
    """
1. **Domain-Trained Compact JEPA (`LeWorldModel`) Wins on FR10**: Training a 10.96M-parameter ViT-Tiny/16 + `SIGReg` model on just 10 Fairino FR10 episodes achieved the **lowest live 1-step prediction error (`0.1021`)** and **~20 ms/step inference (~32 s/cycle)** without needing external DROID weight bundles.
2. **Best Pretrained DROID World Model (`JEPA-WM` / DINOv3 ViT-L/16)**: Among the zero-shot Meta FAIR DROID models, `jepa_wm` achieved the lowest prediction error (`0.1622` live / `0.1651` `--pure_wm`), outperforming both `vjepa2_ac` (`0.5539`) and `dino_wm` (`1.1895`).
3. **Why Hybrid Grounding Matters for Zero-Shot DROID Models**: Zero-shot `--pure_wm` on DROID checkpoints drifts on FR10 because DROID's camera extrinsics and action frame differ from the ZED 2 + Fairino FR10 setup. Combining DROID world-model rollouts with calibrated ZED 3D extrinsics (`config/zed_extrinsics.yaml`) and the `Z >= 80.5 mm` anti-crush floor enables reliable closed-loop pick-and-place.
4. **Compute & VRAM Trade-Off**: `vjepa2_ac` (1B ViT-G/16) required clamping `num_frames_enc=16` and `num_frames_pred=16` to avoid a 69 GB causal-mask RAM OOM, settling at ~5.37 GB static / ~13.0 GB peak VRAM on an RTX 4070 16GB.
"""
)
