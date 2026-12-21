import streamlit as st
import sys
import os

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
from core.manager import get_manager


manager = get_manager()
active_model = manager.active_backend_name

st.markdown(f"## 🏗️ Architecture Explorer ({active_model})")
st.write(f"Explore the dedicated neural network architecture for **{active_model}**.")

if active_model == "OSVI-WM":
    tabs = st.tabs([
        "1. ResNet Encoder",
        "2. Latent Bottleneck",
        "3. Action Model",
        "4. Forward Transition Model",
        "5. Spatial Softmax",
        "6. Temporal Pooler",
        "7. Waypoint Decoder Head"
    ])

    with tabs[0]:
        st.markdown("### 🧠 Shared Encoder (ResNet-18/50)")
        st.write("**Role:** Extracts spatial visual activations from monocular RGB image inputs.")
        st.write("**Input:** RGB Video/Frame tensors of shape `[B, T, 3, H, W]`.")
        st.write("**Output:** Convolutional feature maps of shape `[B, T, 512, H/32, W/32]`.")
        st.write("**Implementation:** ResNet convolutional layers with final pooling removed.")

    with tabs[1]:
        st.markdown("### 🌌 Latent Bottleneck ($Z$)")
        st.write("**Role:** Collapses high-dimensional pixel spaces into dense task-specific feature coordinates.")
        st.write("**Details:** Slices representations into $Z_E$ (expert demonstration features) and $Z_R$ (agent current feature state).")

    with tabs[2]:
        st.markdown("### 🎬 Action Model (Temporal Self-Attention)")
        st.write("**Role:** Models temporal causal dependencies across the expert and agent steps.")
        st.write("**Input:** Concatenation of $Z_E$ and $Z_R$.")
        st.write("**Features:** Employs Multi-Head Non-Local Self-Attention with causal masking.")

    with tabs[3]:
        st.markdown("### 🔮 Forward Transition Model")
        st.write("**Role:** Simulates the environment's dynamics internally (latent imagination).")
        st.write(r"**Rollout:** Predicts the subsequent latent state $\hat{z}_{t+1}$ given the action features and current state $\hat{z}_t$ autoregressively.")
        st.write("**Implementation:** A causal GPT-style Transformer network.")

    with tabs[4]:
        st.markdown("### 📍 Spatial Softmax (Differentiable Coords)")
        st.write("**Role:** Maps feature maps directly into 2D coordinate centers $(x_c, y_c)$ for planning.")
        st.write("**Math:** Computes expected index positions scaled by a 2D Softmax activation map.")

    with tabs[5]:
        st.markdown("### ⚡ Temporal Pooler (Attentive Cross-Attention)")
        st.write("**Role:** Summarizes the entire predicted future trajectory sequence into a single context embedding.")
        st.write("**Implementation:** Learnable query tokens cross-attending over temporal rollout steps.")

    with tabs[6]:
        st.markdown("### 📊 Waypoint Decoder MLP")
        st.write("**Role:** Generates the final 3D robot trajectory coordinates.")
        st.write("**Output:** Sequence of 15 waypoints, each defined as `(u_norm, v_norm, depth, grasp)`.")

elif active_model == "Demo-JEPA":
    tabs = st.tabs([
        "1. V-JEPA 2.1 ViT-Giant Encoder",
        "2. Spatio-Temporal Patch Tokens",
        "3. Dreamer Predictor Subgoal",
        "4. Action-Conditioned Dynamics (F_wm)",
        "5. CEM Latent Space MPC",
        "6. 7-DoF Controller Interface"
    ])

    with tabs[0]:
        st.markdown("### 👁️ V-JEPA 2.1 ViT-Giant Vision Backbone")
        st.write("**Role:** Extracts semantic spatial-temporal patch tokens from RGB inputs with RoPE positional embeddings.")
        st.write("**Input:** RGB video/observation frames `[B, 3, 256, 256]`.")
        st.write("**Output:** 256 latent patch tokens `[B, 256, 1408]` ($16 \\times 16$ spatial grid).")
        st.write("**Paper Link:** Yann LeCun et al., *V-JEPA 2.1 Joint-Embedding Predictive Architecture*.")

    with tabs[1]:
        st.markdown("### 🧱 Spatio-Temporal Patch Token Space ($Z$)")
        st.write("**Role:** Represents the visual scene as high-level abstract geometrical tokens, discarding pixel-level noise and background distractions.")
        st.write("**Details:** Slices representations into $S_{\\text{demo}}$ (reference tokens) and $S_{\\text{obs}}$ (current agent tokens).")

    with tabs[2]:
        st.markdown("### 🔮 Dreamer Predictor (Cross-Attention Subgoal)")
        st.write("**Role:** Cross-attends agent observation queries against demonstration reference keys/values to synthesize the target future latent subgoal $\\hat{s}_{\\text{target}}$.")
        st.write("**Implementation:** Multi-head cross-attention blocks (16 heads, 1024/1408 hidden dims).")

    with tabs[3]:
        st.markdown("### 🎯 Action-Conditioned Dynamics Model ($F_{wm}$)")
        st.write("**Role:** Simulates the causal forward transition $\\hat{s}_{t+1} = F_{wm}(s_t, a_t)$ inside latent space.")
        st.write("**Conditioning:** Conditioned on continuous 7-DoF robot action tokens ($[\\Delta x, \\Delta y, \\Delta z, \\Delta r_x, \\Delta r_y, \\Delta r_z, \\text{gripper}]$).")

    with tabs[4]:
        st.markdown("### ⚡ CEM Latent Space Trajectory Planner")
        st.write("**Role:** Optimizes candidate action sequences using the Cross-Entropy Method (CEM) to minimize latent L1 distance to the goal.")
        st.write("**Parameters:** 100 candidate samples, 10 elite selections, 15 CEM iterations, 5 rollout steps.")

    with tabs[5]:
        st.markdown("### 🦾 7-DoF Robot Controller Interface")
        st.write("**Role:** Directly streams planned continuous action commands to physical robot controllers (Fairino FR10 / Sawyer).")
        st.write("**Safety:** Cartesian delta clamping (max 100mm/step) and adaptive goal advancement ($D_k < 1.0$).")

elif active_model == "LeWorldModel":
    tabs = st.tabs([
        "1. Scratch ViT-Tiny/16 Encoder",
        "2. 192-Dim Latent Space + SIGReg",
        "3. 6-Layer ARPredictor",
        "4. CEM Latent Planner (~20 ms)",
        "5. Fairino FR10 + ZED 3D Grounding",
    ])

    with tabs[0]:
        st.markdown("### 🔎 Scratch ViT-Tiny/16 Encoder + MLP Projector")
        st.write("**Role:** Encodes `224 x 224` RGB observations directly from pixels without any external pretrained DROID/ImageNet backbone.")
        st.write("**Input:** RGB frame history `[B, 3, 3, 224, 224]` (`history_size = 3`).")
        st.write("**Output:** `196` patch tokens (`14 x 14` grid) projected via `MLP(192 -> 512 -> 192)`.")
        st.write("**Total Model Size:** `10.96M` parameters.")

    with tabs[1]:
        st.markdown("### 🌌 192-Dim Latent Space & `SIGReg` Regularizer")
        st.write("**Role:** Prevents latent representation collapse during end-to-end training on small robot datasets (10 FR10 episodes).")
        st.write("**Loss Function:** Next-embedding MSE (`val_mse = 0.02079`) + `SIGReg` isotropic Gaussian regularization.")
        st.write("**Live FR10 Fidelity:** `0.1021` mean 1-step L1 prediction error (lowest across all 4 tested models).")

    with tabs[2]:
        st.markdown("### 🔮 6-Layer Autoregressive `ARPredictor`")
        st.write("**Role:** Predicts future latent embeddings conditioned on past context embeddings and 7-DoF action embeddings.")
        st.write("**Specs:** `depth=6`, `heads=6`, `mlp_dim=768`, `hidden_dim=192`, `history_size=3`.")

    with tabs[3]:
        st.markdown("### ⚡ Fast CEM Latent Planner (`LeWMRunner`)")
        st.write("**Role:** Optimizes 7-DoF Cartesian delta actions in latent space with `~20 ms/step` latency (`~32 s` per 40-step cycle).")
        st.write("**Config:** `cem_steps=3`, `samples=64`, `horizon=2`, `topk=8` (action stats normalized from FR10 episodes).")

    with tabs[4]:
        st.markdown("### 🦾 Fairino FR10 + ZED 3D Grounding")
        st.write("**Role:** Executes 7-DoF commands on the Fairino FR10 with calibrated ZED 2 extrinsics (`config/zed_extrinsics.yaml`) and `Z >= 80.5 mm` anti-crush floor.")

elif active_model == "V-JEPA 2 AC":
    tabs = st.tabs([
        "1. V-JEPA 2 ViT-G/16 (1B) Encoder",
        "2. 24-Layer AC Predictor",
        "3. Memory-Safe Frame Windowing",
        "4. CEM Latent MPC Planner",
        "5. Fairino FR10 Execution",
    ])

    with tabs[0]:
        st.markdown("### 👁️ V-JEPA 2 ViT-G/16 (1B Parameter) Encoder")
        st.write("**Role:** Extracts dense spatio-temporal visual patch tokens from `256 x 256` RGB frames.")
        st.write("**Output:** `256` patch tokens (`16 x 16` grid) of dimension `1408`.")

    with tabs[1]:
        st.markdown("### 🔮 24-Layer Action-Conditioned Predictor (`vjepa2_ac_droid`)")
        st.write("**Role:** Predicts future latent patch states conditioned on 7-DoF DROID robot actions.")
        st.write("**Live FR10 Performance:** `0.553948` mean 1-step L1 prediction error (`0.541844` in `--pure_wm` mode).")

    with tabs[2]:
        st.markdown("### 🧠 Memory-Safe Windowing (`num_frames=16`)")
        st.write("**Engineering Fix (`jepa_comparision_dec2026`):** Clamped `num_frames_enc=16` and `num_frames_pred=16` in `dino_wm_runner.py` to prevent a 69 GB causal-mask RAM OOM.")
        st.write("**VRAM Usage:** `~5.37 GB` static / `~13.0 GB` peak on RTX 4070 16GB.")

    with tabs[3]:
        st.markdown("### 🎯 CEM Latent MPC (`deploy_config_fast.yaml`)")
        st.write("**Config:** `cem_steps=3`, `samples=32`, `rollout=2`, `topk=6`.")
        st.write("**FR10 Cycle Time (30 steps):** `3m 09s` live closed-loop (`~6.30 s/step`) | `2m 51s` `--pure_wm` (`~5.70 s/step`).")

    with tabs[4]:
        st.markdown("### 🦾 Fairino FR10 + ZED 3D Grounding")
        st.write("**Role:** Pairs DROID world-model rollouts with ZED 3D extrinsic grounding (`Z >= 80.5 mm`) for reliable physical pick-and-place.")
