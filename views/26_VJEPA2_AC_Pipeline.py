import streamlit as st
import sys
import os
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.manager import get_manager

manager = get_manager()

st.markdown("## 🎬 Stage 26: V-JEPA 2 AC (`vjepa2_ac`) DROID Pipeline Explorer")
st.markdown(
    "Examine Meta FAIR's **V-JEPA 2 AC** (`vjepa2_ac_droid`: ViT-G/16 1B + 24-Layer Action-Conditioned Predictor) "
    "benchmarked on the Fairino FR10 + ZED 2."
)

col_opt1, col_opt2 = st.columns([1, 1])
with col_opt1:
    checkpoints = manager.get_active_backend().get_supported_checkpoints()
    selected_ckpt_name = st.selectbox(
        "Select V-JEPA 2 AC Checkpoint", list(checkpoints.keys()), key="vjepa2_ac_ckpt_select"
    )
    ckpt_path = checkpoints[selected_ckpt_name]

with col_opt2:
    trajectories = manager.get_active_backend().get_default_trajectories()
    selected_traj_name = st.selectbox(
        "Select Trajectory Episode", list(trajectories.keys()), key="vjepa2_ac_traj_select"
    )
    traj_path = trajectories[selected_traj_name]

if st.button("🚀 Load Checkpoint & Run V-JEPA 2 AC Rollout", use_container_width=True):
    with st.spinner("Running 24-layer Action-Conditioned Predictor rollout..."):
        try:
            backend = manager.get_active_backend()
            backend.load_model(ckpt_path)
            traj_data = backend.load_trajectory(traj_path)
            tensors = backend.run_inference(traj_data["images"], traj_data["context"])

            st.session_state["captured_tensors"] = tensors
            st.session_state["loaded_trajectory"] = traj_data
            st.success("✅ V-JEPA 2 AC rollout completed successfully!")
        except Exception as e:
            st.error(f"Error executing V-JEPA 2 AC pipeline: {e}")

st.divider()

st.markdown("### 🏭 Fairino FR10 Lab Benchmark Highlights (`jepa_comparision_dec2026`)")
col_m1, col_m2, col_m3, col_m4 = st.columns(4)
with col_m1:
    st.metric("Side-View Cycle (30 steps)", "3m 09s", "~6.30 s/step")
with col_m2:
    st.metric("Pure-WM Cycle (30 steps)", "2m 51s", "~5.70 s/step")
with col_m3:
    st.metric("Mean 1-Step Pred Error", "0.5539", "0.5418 (--pure_wm)")
with col_m4:
    st.metric("Peak VRAM (RTX 4070)", "~13.0 GB", "num_frames=16")

if "captured_tensors" in st.session_state and st.session_state["captured_tensors"] is not None:
    tensors = st.session_state["captured_tensors"]
    st.divider()
    st.markdown("### 📊 V-JEPA 2 AC Captured Latent Tensors")

    col_t1, col_t2, col_t3 = st.columns(3)
    with col_t1:
        st.metric("Input Resolution", "256 x 256")
        st.metric("Encoder Backbone", "V-JEPA 2 ViT-G/16 (1B)")
    with col_t2:
        st.metric("Latent Token Grid", "256 Tokens x 1408 Dim")
        st.metric("Predictor Depth", "24 AC Transformer Layers")
    with col_t3:
        st.metric("OOM Fix Applied", "num_frames_enc/pred = 16")
        st.metric("Action Output", "7-DoF CEM Delta Trajectory")

    if "predicted_latent_states" in tensors:
        rollout_tensor = tensors["predicted_latent_states"]
        st.markdown(f"**24-Layer Depth Latent Rollout Shape:** `{list(rollout_tensor.shape)}`")
        step_idx = st.slider("Select Prediction Rollout Layer Step", 0, rollout_tensor.shape[1] - 1, 0)
        step_feat = rollout_tensor[0, step_idx].numpy()
        st.info(
            f"💡 Inspecting Latent Step {step_idx + 1} / {rollout_tensor.shape[1]}. "
            f"Mean activation magnitude: `{float(np.mean(np.abs(step_feat))):.4f}`"
        )
