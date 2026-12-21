import streamlit as st
import sys
import os
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.manager import get_manager

manager = get_manager()

st.markdown("## ⚡ Stage 25: LeWorldModel (`lewm`) FR10 Pipeline Explorer")
st.markdown(
    "Examine **LeWorldModel** (Scratch ViT-Tiny/16 + 6-Layer `ARPredictor` + `SIGReg`, 10.96M params) "
    "trained directly on 10 Fairino FR10 pick-and-place episodes (`val_mse = 0.02079`)."
)

col_opt1, col_opt2 = st.columns([1, 1])
with col_opt1:
    checkpoints = manager.get_active_backend().get_supported_checkpoints()
    selected_ckpt_name = st.selectbox(
        "Select LeWorldModel Checkpoint", list(checkpoints.keys()), key="lewm_ckpt_select"
    )
    ckpt_path = checkpoints[selected_ckpt_name]

with col_opt2:
    trajectories = manager.get_active_backend().get_default_trajectories()
    selected_traj_name = st.selectbox(
        "Select Trajectory Episode", list(trajectories.keys()), key="lewm_traj_select"
    )
    traj_path = trajectories[selected_traj_name]

if st.button("🚀 Load Checkpoint & Run LeWorldModel Rollout", use_container_width=True):
    with st.spinner("Running 6-layer ARPredictor rollout & SIGReg latent CEM planning..."):
        try:
            backend = manager.get_active_backend()
            backend.load_model(ckpt_path)
            traj_data = backend.load_trajectory(traj_path)
            tensors = backend.run_inference(traj_data["images"], traj_data["context"])

            st.session_state["captured_tensors"] = tensors
            st.session_state["loaded_trajectory"] = traj_data
            st.success("✅ LeWorldModel rollout completed successfully!")
        except Exception as e:
            st.error(f"Error executing LeWorldModel pipeline: {e}")

st.divider()

st.markdown("### 🏭 Fairino FR10 Lab Benchmark Highlights (`jepa_comparision_dec2026`)")
col_m1, col_m2, col_m3, col_m4 = st.columns(4)
with col_m1:
    st.metric("Step Latency", "~20 ms/step", "Fastest on FR10")
with col_m2:
    st.metric("Cycle Time (40 steps)", "~32 s/cycle")
with col_m3:
    st.metric("Live 1-Step Pred Error", "0.1021", "Lowest across all 4 models")
with col_m4:
    st.metric("Parameters / Val MSE", "10.96M / 0.02079")

if "captured_tensors" in st.session_state and st.session_state["captured_tensors"] is not None:
    tensors = st.session_state["captured_tensors"]
    st.divider()
    st.markdown("### 📊 LeWorldModel Captured Latent Tensors")

    col_t1, col_t2, col_t3 = st.columns(3)
    with col_t1:
        st.metric("Input Resolution", "224 x 224")
        st.metric("Encoder Backbone", "Scratch ViT-Tiny/16 + MLP")
    with col_t2:
        st.metric("Latent Token Grid", "196 Tokens x 192 Dim")
        st.metric("Predictor", "6-Layer ARPredictor (history=3)")
    with col_t3:
        st.metric("Regularizer", "SIGReg + Next-Embedding MSE")
        st.metric("Action Output", "7-DoF CEM Delta Trajectory")

    if "predicted_latent_states" in tensors:
        rollout_tensor = tensors["predicted_latent_states"]
        st.markdown(f"**6-Step ARPredictor Rollout Shape:** `{list(rollout_tensor.shape)}`")
        step_idx = st.slider("Select Prediction Rollout Step", 0, rollout_tensor.shape[1] - 1, 0)
        step_feat = rollout_tensor[0, step_idx].numpy()
        st.info(
            f"💡 Inspecting Latent Step {step_idx + 1} / {rollout_tensor.shape[1]}. "
            f"Mean activation magnitude: `{float(np.mean(np.abs(step_feat))):.4f}`"
        )
