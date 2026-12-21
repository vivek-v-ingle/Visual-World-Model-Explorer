import streamlit as st
import sys
import os

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
from core.manager import get_manager

manager = get_manager()

# -------------------------------------------------------------
# Main View Header & Dashboards
# -------------------------------------------------------------
st.markdown('<div class="premium-header">🔮 Visual World Model Explorer</div>', unsafe_allow_html=True)
st.markdown(f'<div class="premium-subheader">Interactive Pipeline & Tensor Debugger — Currently Viewing: <b>{manager.active_backend_name}</b></div>', unsafe_allow_html=True)

st.divider()

# Model Specific Dashboard View
if manager.active_backend_name == "OSVI-WM":
    col_main, col_stats = st.columns([2, 1])
    with col_main:
        st.markdown('<div class="model-badge">OSVI-WM Active</div>', unsafe_allow_html=True)
        st.markdown("""
        ### 📍 OSVI-WM: One-Shot Visual Imitation World Model
        **OSVI-WM** simulates future robotic trajectories directly in **spatial-feature coordinate space** using differentiable spatial softmax:
        
        1. **ResNet-18/50 Shared Encoder:** Extracts high-resolution spatial feature maps `[B, 512, 8, 10]`.
        2. **Causal Action Model:** Encodes cross-embodiment demonstration context and agent current observation.
        3. **Autoregressive GPT Forward Model:** Rolls out future latent states step-by-step in imagination.
        4. **Differentiable Spatial Softmax:** Maps feature heatmaps directly to continuous 2D/3D coordinates without decoding pixels.
        5. **Waypoint Decoder Head:** Dispatches 15 3D Cartesian waypoints $(x, y, z, \\text{grasp})$ to the robot.
        """)
        
        st.info("💡 **Next Step:** Use the sidebar to open **`End-to-End Pipeline`** or **`Input & Trajectory`** to step through the OSVI-WM dataflow.")

    with col_stats:
        st.markdown('<div class="model-card">', unsafe_allow_html=True)
        st.markdown("### ⚙️ OSVI-WM Specifications")
        st.write("- **Backbone:** ResNet-18 / ResNet-50")
        st.write("- **Latent Dimension ($Z$):** `512 x 8 x 10`")
        st.write("- **Planning Decoder:** Attentive Pooling + MLP Head")
        st.write("- **Output Space:** 15 3D Cartesian Waypoints `(u, v, d, grasp)`")
        st.write("- **Coordinate Mapping:** Camera frame $\\rightarrow$ Robot Base ($T_{\\text{cam2base}}$)")
        st.write("- **Target Robots:** Franka Emika Panda, Fairino FR10, UR5")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("### 🗺️ OSVI-WM Pipeline Flowchart")
    st.markdown("""
    ```mermaid
    graph TD
        classDef stage fill:#1e1b4b,stroke:#818cf8,stroke-width:2px,color:#f8fafc;
        classDef tensor fill:#064e3b,stroke:#34d399,stroke-width:1px,color:#f8fafc;

        V[🎥 1. Demonstration Video: 10 Context Frames] -->|Video E_1:10| E[🔎 2. ResNet-18 Shared Encoder]
        O[📷 3. Agent Current Workspace Observation] -->|Frame R_1| E
        E -->|Context Features Z_E: 10x512x8x10| AM[🎬 4. Causal Action Model]
        E -->|Agent Features Z_R: 1x512x8x10| AM
        AM -->|Action Tokens: 1x512x8x10| FM[🔮 5. Autoregressive GPT Forward Model]
        FM -->|Foreseen Latent Futures z_hat_t+1: 5x512x8x10| SS[📍 6. Differentiable Spatial Softmax]
        SS -->|2D Spatial Coords: 5x1024| TP[⚡ 7. Attentive Temporal Pooler]
        TP -->|Pooled Embedding: 1x1024| WD[📊 8. Waypoint Decoder MLP]
        WD -->|15 Waypoints u,v,depth,grasp| TC[📐 9. Cam-to-Base Calibration T_cam2base]
        TC -->|"Physical (X, Y, Z) Trajectory in mm"| R[🦾 10. Robot Arm Execution / Fairino FR10]

        class V,E,AM,FM,SS,TP,WD,TC,R stage;
        class O tensor;
    ```
    """)

elif manager.active_backend_name == "Demo-JEPA":
    col_main, col_stats = st.columns([2, 1])
    with col_main:
        st.markdown('<div class="model-badge">Demo-JEPA Active</div>', unsafe_allow_html=True)
        st.markdown(r"""
        ### 🧠 Demo-JEPA: Joint-Embedding Predictive Architecture
        **Demo-JEPA** operates entirely in **abstract latent embedding space**, discarding raw pixel noise and planning directly in latent representations:
        
        1. **V-JEPA 2.1 ViT-Giant Encoder:** Encodes frames into 256 spatio-temporal patch tokens `[B, 256, 1408]`.
        2. **Dreamer Predictor:** Cross-attends demonstration frames to synthesize latent subgoals $\hat{s}_{target}$.
        3. **Action-Conditioned World Model ($F_{wm}$):** Simulates prospective latent rollouts conditioned on candidate actions.
        4. **CEM Latent Trajectory Planner:** Samples continuous candidate actions and optimizes 7-DoF deltas via Cross-Entropy Method.
        5. **7-DoF Joint / Controller Stream:** Dispatches $[\Delta x, \Delta y, \Delta z, \Delta r_x, \Delta r_y, \Delta r_z, \text{gripper}]$ commands directly to physical robots (Fairino FR10 / Sawyer).
        """)
        
        st.info("💡 **Next Step:** Use the sidebar to open **`Real Demo-JEPA Pipeline`** to run live latent rollouts and CEM optimization.")

    with col_stats:
        st.markdown('<div class="model-card">', unsafe_allow_html=True)
        st.markdown("### ⚙️ Demo-JEPA Specifications")
        st.write("- **Backbone:** V-JEPA 2.1 ViT-Giant (RoPE)")
        st.write("- **Latent Dimension ($Z$):** `256 x 1408` (16x16 patch grid)")
        st.write("- **Subgoal Module:** Dreamer Cross-Attention Predictor")
        st.write("- **Planner:** Cross-Entropy Method (CEM) Latent MPC")
        st.write("- **Output Space:** 7-DoF Robot Actions / Joint angles ($qpos$)")
        st.write("- **Target Robots:** Fairino FR10, Sawyer, Franka")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("### 🗺️ Demo-JEPA Pipeline Flowchart")
    st.markdown("""
    ```mermaid
    graph TD
        classDef stage fill:#1e1b4b,stroke:#818cf8,stroke-width:2px,color:#f8fafc;
        classDef tensor fill:#064e3b,stroke:#34d399,stroke-width:1px,color:#f8fafc;

        V[🎥 1. Reference Video / Episode Demonstration] -->|Frames x_1:T| E[🔎 2. V-JEPA 2.1 ViT-Giant Encoder]
        O[📷 3. Agent Current Observation Frame] -->|Frame x_obs| E
        E -->|Demo Tokens s_demo: 256x1408| DP[🔮 4. Dreamer Predictor Cross-Attention]
        E -->|Obs Tokens s_obs: 256x1408| DP
        DP -->|Synthesized Latent Subgoal s_hat_target: 256x1408| CEM[🎯 5. CEM Latent Space Trajectory Planner]
        R[🤖 6. Robot TCP Pose State] -->|Conditioning| CEM
        CEM -->|Rollout Evaluation via F_wm Latent Dynamics| CEM
        CEM -->|7-DoF Deltas: dx,dy,dz,drx,dry,drz,gripper| FR[🦾 7. Fairino FR10 Robot Controller Driver]
        FR -->|Adaptive Subgoal Tracker: D_k < 1.0| V

        class V,E,DP,CEM,FR stage;
        class O,R tensor;
    ```
    """)

elif manager.active_backend_name == "DINO-WM":
    col_main, col_stats = st.columns([2, 1])
    with col_main:
        st.markdown('<div class="model-badge">DINO-WM Active</div>', unsafe_allow_html=True)
        st.markdown(r"""
        ### 🦕 DINO-WM: DINOv2 Visual World Model
        **DINO-WM** (Meta FAIR) employs frozen **DINOv2 ViT-S/14** spatial patch embeddings paired with a 6-layer action-conditioned ViT predictor:
        
        1. **DINOv2 ViT-S/14 Encoder:** Encodes 224x224 RGB frames into 256 spatial patch tokens `[B, 256, 384]`.
        2. **6-Depth ViTPredictor:** Action-conditioned forward transformer predicts future latent patch representations.
        3. **Latent Patch Attention Retargeting:** Computes patch-wise attention maps for object-centric tracking.
        4. **CEM / MPPI Latent Planner:** Evaluates candidate 7-DoF actions against target subgoal representations using $L_1$ objective ($L_{1,\text{thresh}} = 0.70$).
        """)
        
        st.info("💡 **Next Step:** Use the sidebar to open **`DINO-WM Pipeline`** to run live 6-step depth rollouts.")

    with col_stats:
        st.markdown('<div class="model-card">', unsafe_allow_html=True)
        st.markdown("### ⚙️ DINO-WM Specifications")
        st.write("- **Backbone:** DINOv2 ViT-S/14 ($224 \\times 224$)")
        st.write("- **Latent Dimension ($Z$):** `256 x 384` (16x16 patch grid)")
        st.write("- **Predictor Depth:** 6-Layer Action-Conditioned Transformer")
        st.write("- **Planner:** CEM Latent MPC ($L_1$ threshold = 0.70)")
        st.write("- **Target Robots:** DROID benchmark, Fairino FR10, RoboCasa")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("### 🗺️ DINO-WM Pipeline Flowchart")
    st.markdown("""
    ```mermaid
    graph TD
        classDef stage fill:#1e1b4b,stroke:#818cf8,stroke-width:2px,color:#f8fafc;
        classDef tensor fill:#064e3b,stroke:#34d399,stroke-width:1px,color:#f8fafc;

        O[📷 1. 224x224 RGB Workspace Frame] --> E[🔎 2. DINOv2 ViT-S/14 Encoder]
        E -->|256 Spatial Patch Tokens: 256x384| VP[🔮 3. 6-Depth ViTPredictor]
        A[🦾 4. Candidate 7-DoF Actions] -->|Conditioning| VP
        VP -->|6-Step Latent Rollout z_hat_1:6| CEM[🎯 5. CEM Latent Space Planner]
        CEM -->|Optimal 7-DoF Actions dx,dy,dz,drx,dry,drz,gripper| R[🦾 6. Fairino FR10 Execution]

        class O,E,VP,A,CEM,R stage;
    ```
    """)

elif manager.active_backend_name == "JEPA-WM":
    col_main, col_stats = st.columns([2, 1])
    with col_main:
        st.markdown('<div class="model-badge">JEPA-WM Active</div>', unsafe_allow_html=True)
        st.markdown(r"""
        ### 🧠 JEPA-WM: DINOv3 12-Layer Deep Latent World Model
        **JEPA-WM** combines Meta FAIR's **DINOv3 ViT-L/16** vision backbone with a deep 12-layer action-conditioned predictor for long-horizon latent planning:
        
        1. **DINOv3 ViT-L/16 Encoder:** Extracts high-capacity 1024-dimensional patch representations `[B, 256, 1024]`.
        2. **12-Depth Action-Conditioned Predictor:** Deep transformer dynamics model capable of long-horizon temporal rollouts.
        3. **Dreamer Cross-Attention Subgoal Module:** Synthesizes prospective goal representations $\hat{s}_{\text{target}}$.
        4. **7-DoF Joint & Gripper Controller Stream:** Streams continuous Cartesian deltas directly to physical robot arms.
        """)
        
        st.info("💡 **Next Step:** Use the sidebar to open **`JEPA-WM 12-Layer Pipeline`** to run live 12-step depth rollouts.")

    with col_stats:
        st.markdown('<div class="model-card">', unsafe_allow_html=True)
        st.markdown("### ⚙️ JEPA-WM Specifications")
        st.write("- **Backbone:** DINOv3 ViT-L/16 ($256 \\times 256$)")
        st.write("- **Latent Dimension ($Z$):** `256 x 1024` (16x16 patch grid)")
        st.write("- **Predictor Depth:** 12-Layer Deep Transformer")
        st.write("- **Subgoal Module:** Dreamer Cross-Attention Predictor")
        st.write("- **Target Robots:** DROID, Fairino FR10, Sawyer")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("### 🗺️ JEPA-WM Pipeline Flowchart")
    st.markdown("""
    ```mermaid
    graph TD
        classDef stage fill:#1e1b4b,stroke:#818cf8,stroke-width:2px,color:#f8fafc;
        classDef tensor fill:#064e3b,stroke:#34d399,stroke-width:1px,color:#f8fafc;

        O[📷 1. 256x256 RGB Frame] --> E[🔎 2. DINOv3 ViT-L/16 Encoder]
        E -->|Patch Tokens: 256x1024| DP[🔮 3. Dreamer Subgoal Cross-Attention]
        DP -->|Subgoal s_hat_target: 256x1024| VP[🔮 4. 12-Depth Deep Action-Conditioned Predictor]
        A[🦾 5. Candidate 7-DoF Actions] -->|Conditioning| VP
        VP -->|12-Step Deep Latent Rollout| CEM[🎯 6. CEM Latent Space MPC]
        CEM -->|7-DoF Deltas| R[🦾 7. Fairino FR10 Execution]

        class O,E,DP,VP,A,CEM,R stage;
    ```
    """)

elif manager.active_backend_name == "LeWorldModel":
    col_main, col_stats = st.columns([2, 1])
    with col_main:
        st.markdown('<div class="model-badge">LeWorldModel (FR10) Active</div>', unsafe_allow_html=True)
        st.markdown(r"""
        ### ⚡ LeWorldModel (`lewm`): End-to-End Pixel JEPA + SIGReg
        **LeWorldModel** is a compact, domain-trained world model (**10.96M parameters**) trained directly on **10 Fairino FR10 pick-and-place episodes** (`val_mse = 0.02079`), achieving the **fastest inference (~20 ms/step)** and **lowest live 1-step prediction error (`0.1021`)**:

        1. **Scratch ViT-Tiny/16 Encoder + MLP Projector:** Encodes 224×224 RGB frames into compact 192-dim latent embeddings (`196` patch tokens `[14×14]`).
        2. **Action Embedder:** Projects 7-DoF Fairino delta actions $[\Delta x, \Delta y, \Delta z, \Delta r_x, \Delta r_y, \Delta r_z, \text{gripper}]$ into 192-dim conditioning tokens.
        3. **6-Layer Autoregressive `ARPredictor`:** Rolls out future latent embeddings over a `history=3` context window (`6` heads, `768` MLP dim).
        4. **SIGReg + Next-Embedding MSE:** Self-supervised isotropic Gaussian regularization prevents representation collapse without needing external pretrained weights.
        5. **CEM Latent MPC (`LeWMRunner`):** Optimizes 7-DoF actions in ~20 ms/step (`~32 s` per 40-step cycle) with ZED 3D grounding and `Z >= 80.5 mm` anti-crush floor.
        """)

        st.info("💡 **Next Step:** Use the sidebar to open **`LeWorldModel FR10 Pipeline`** or **`Architecture Explorer`** to inspect the 10.96M-parameter pipeline.")

    with col_stats:
        st.markdown('<div class="model-card">', unsafe_allow_html=True)
        st.markdown("### ⚙️ LeWorldModel Specifications")
        st.write("- **Backbone:** Scratch ViT-Tiny/16 + MLP (`224 x 224`)")
        st.write("- **Latent Dimension ($Z$):** `196 x 192` (`14x14` patch grid)")
        st.write("- **Predictor:** 6-Layer `ARPredictor` (`history=3`, 6 heads)")
        st.write("- **Total Parameters:** `10.96M` (`val_mse = 0.02079`)")
        st.write("- **FR10 Live Speed:** **~20 ms/step** (`~32 s` / 40-step cycle)")
        st.write("- **FR10 Live 1-Step Error:** **`0.1021`** (Lowest of all 4 models)")
        st.write("- **Target Robot:** Fairino FR10 + ZED 2")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("### 🗺️ LeWorldModel (`lewm`) Pipeline Flowchart")
    st.markdown("""
    ```mermaid
    graph TD
        classDef stage fill:#1e1b4b,stroke:#818cf8,stroke-width:2px,color:#f8fafc;
        classDef tensor fill:#064e3b,stroke:#34d399,stroke-width:1px,color:#f8fafc;

        O[📷 1. Live ZED 224x224 RGB History t-2..t] --> E[🔎 2. Scratch ViT-Tiny/16 + MLP Projector]
        G[🎯 3. Reference Goal Frame o_goal] --> E
        E -->|192-dim Latent Embeddings z_t-2:t| AR[🔮 4. 6-Layer ARPredictor + SIGReg]
        A[🦾 5. Candidate 7-DoF Actions] -->|Action Embedder 192-dim| AR
        AR -->|Predicted Next Embeddings z_hat_t+1:t+H| CEM[⚡ 6. CEM Latent Planner ~20 ms/step]
        CEM -->|Optimal 7-DoF Delta + ZED 3D Grounding| R[🦾 7. Fairino FR10 Execution Z >= 80.5mm]

        class O,E,AR,CEM,R stage;
        class G,A tensor;
    ```
    """)

elif manager.active_backend_name == "V-JEPA 2 AC":
    col_main, col_stats = st.columns([2, 1])
    with col_main:
        st.markdown('<div class="model-badge">V-JEPA 2 AC Active</div>', unsafe_allow_html=True)
        st.markdown(r"""
        ### 🎬 V-JEPA 2 AC (`vjepa2_ac`): 1B Spatio-Temporal Video World Model
        **V-JEPA 2 AC** (Meta FAIR `vjepa2_ac_droid`) pairs a **1-Billion parameter ViT-G/16** video encoder with a **24-layer Action-Conditioned Predictor**, benchmarked live on the Fairino FR10 + ZED 2:

        1. **V-JEPA 2 ViT-G/16 (1B) Encoder:** Encodes 256×256 RGB frames into high-capacity spatio-temporal patch tokens `[B, 256, 1408]`.
        2. **Memory-Safe Windowing (`num_frames=16`):** Clamps `num_frames_enc=16` and `num_frames_pred=16` to prevent 69 GB causal-mask RAM OOM (~5.37 GB static / ~13.0 GB peak VRAM on RTX 4070 16GB).
        3. **24-Layer Action-Conditioned Predictor:** Models fine-grained latent transitions conditioned on 7-DoF DROID-frame delta actions.
        4. **CEM Latent MPC (`deploy_config_fast.yaml`):** Optimizes 7-DoF deltas (`cem_steps=3, samples=32, rollout=2`) achieving `0.5539` live 1-step error (`0.5418` in `--pure_wm`).
        5. **ZED 3D Grounding + Anti-Crush Floor:** Bridges DROID camera-frame mismatch to physical Fairino FR10 coordinates (`Z >= 80.5 mm`).
        """)

        st.info("💡 **Next Step:** Use the sidebar to open **`V-JEPA 2 AC Pipeline`** or **`Architecture Explorer`** to inspect the 24-layer predictor.")

    with col_stats:
        st.markdown('<div class="model-card">', unsafe_allow_html=True)
        st.markdown("### ⚙️ V-JEPA 2 AC Specifications")
        st.write("- **Backbone:** V-JEPA 2 ViT-G/16 1B (`256 x 256`)")
        st.write("- **Latent Dimension ($Z$):** `256 x 1408` (`16x16` patch grid)")
        st.write("- **Predictor Depth:** 24-Layer Action-Conditioned Transformer")
        st.write("- **VRAM Footprint:** ~5.37 GB static / ~13.0 GB peak (RTX 4070)")
        st.write("- **FR10 Cycle Time (30 steps):** `3m 09s` live | `2m 51s` `--pure_wm`")
        st.write("- **FR10 1-Step Error:** `0.5539` live | `0.5418` `--pure_wm`")
        st.write("- **Target Robots:** DROID benchmark, Fairino FR10")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("### 🗺️ V-JEPA 2 AC (`vjepa2_ac`) Pipeline Flowchart")
    st.markdown("""
    ```mermaid
    graph TD
        classDef stage fill:#1e1b4b,stroke:#818cf8,stroke-width:2px,color:#f8fafc;
        classDef tensor fill:#064e3b,stroke:#34d399,stroke-width:1px,color:#f8fafc;

        O[📷 1. Live ZED 256x256 RGB Frame] --> E[🔎 2. V-JEPA 2 ViT-G/16 1B Encoder]
        G[🎯 3. Reference Goal Frame o_goal] --> E
        E -->|256 Tokens x 1408 Dim| AC[🔮 4. 24-Layer Action-Conditioned Predictor]
        A[🦾 5. Candidate 7-DoF Actions] -->|Conditioning num_frames=16| AC
        AC -->|Predicted Latent States z_hat_t+1:t+H| CEM[🎯 6. CEM Latent MPC Planner]
        CEM -->|7-DoF Deltas + ZED 3D Grounding| R[🦾 7. Fairino FR10 Execution Z >= 80.5mm]

        class O,E,AC,CEM,R stage;
        class G,A tensor;
    ```
    """)

elif manager.active_backend_name == "VILMA Baseline":
    col_main, col_stats = st.columns([2, 1])
    with col_main:
        st.markdown('<div class="model-badge">VILMA Baseline Active</div>', unsafe_allow_html=True)
        st.markdown(r"""
        ### 📊 VILMA: Visual Imitation Learning with Detection & Tracking
        **VILMA** serves as the **classical tracking-based baseline reference**. It uses explicit 2D object detectors and 3D hand tracking to extract geometric trajectories from one-shot human video demonstrations:
        
        1. **YOLOv8x Object Detector:** Detects task object bounding boxes across video frames.
        2. **MediaPipe 21-Hand Landmarker:** Tracks human hand 3D spatial points.
        3. **GMM Motion-Gated Event Segmentation:** Detects exact grasp (pick) and release (place) frame indices.
        4. **Skill Reuse & Retargeting Engine:** Remaps hand trajectory coordinates onto new target frames.
        5. **Robot Trajectory Exporter:** Outputs 30-point Cartesian hand trajectories $[X, Y, Z]$ for Fairino FR10 / Sawyer controllers.
        """)
        
        st.info("💡 **Next Step:** Use the sidebar to open **`VILMA Tracking Pipeline`** to inspect object detection, MediaPipe hand keypoints, and GMM event segmentation.")

    with col_stats:
        st.markdown('<div class="model-card">', unsafe_allow_html=True)
        st.markdown("### ⚙️ VILMA Baseline Specifications")
        st.write("- **Backbone:** YOLOv8x + MediaPipe 21-Hands")
        st.write("- **Input Mode:** Stereo RGB-D / Monocular Video")
        st.write("- **Trajectory Output:** 30 Dense 3D Hand Points $[X, Y, Z]$")
        st.write("- **Event Detection:** GMM Motion-Gated Grasp/Release")
        st.write("- **Inference Speed:** **~1.2 ms** (Ultra-Fast CPU Processing)")
        st.write("- **Target Robots:** Fairino FR10, Sawyer")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("### 🗺️ VILMA Baseline Pipeline Flowchart")
    st.markdown("""
    ```mermaid
    graph TD
        classDef stage fill:#1e1b4b,stroke:#818cf8,stroke-width:2px,color:#f8fafc;
        classDef tensor fill:#064e3b,stroke:#34d399,stroke-width:1px,color:#f8fafc;

        V[🎥 1. Demonstration Video / SVO Stereo Input] --> Y[🔎 2. YOLOv8x Object Detector]
        V --> MP[✋ 3. MediaPipe 21-Hand Landmarker]
        Y -->|Object Bounding Boxes| GMM[📌 4. GMM Grasp/Release Motion Segmentation]
        MP -->|3D Hand Landmark Coordinates| GMM
        GMM -->|Grasp & Release Frame Indices| RE[🔄 5. Skill Reuse & Trajectory Retargeting]
        RE -->|30 Hand Trajectory Points X,Y,Z| R[🦾 6. Fairino FR10 Controller Driver]

        class V,Y,MP,GMM,RE,R stage;
    ```
    """)
