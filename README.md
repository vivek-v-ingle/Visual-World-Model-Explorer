# 🔮 Visual World Model Explorer

An interactive educational platform, neural network debugger, and comparative toolkit designed to help students, researchers, and robotics engineers visually deconstruct and understand predictive latent world models.

---

## 🌟 Overview & Purpose

World Models enable robots to "imagine" the future consequences of their actions in latent feature space before executing them in the physical world. However, deep world model architectures often function as complex black boxes.

**Visual World Model Explorer** breaks open this black box by providing:
1. **Interactive Neural Network Debugger:** Step sequentially through every layer and tensor operation (Encoder, Latent Space, Causal Dynamics, Spatial Softmax, CEM Latent MPC, and Waypoint Heads).
2. **Multi-Model Support:** Compare different world model paradigms side-by-side:
   - **LeWorldModel (`lewm`, FR10-Trained):** Scratch ViT-Tiny/16 ($224 \times 224$) + 6-Layer `ARPredictor` + `SIGReg` (10.96M params), ~20 ms/step on Fairino FR10.
   - **JEPA-WM (DINOv3):** DINOv3 ViT-L/16 ($256 \times 256$) + 12-Layer Deep Latent Predictor + Subgoal Cross-Attention.
   - **V-JEPA 2 AC (Meta FAIR):** V-JEPA 2 ViT-G/16 1B ($256 \times 256$) + 24-Layer Action-Conditioned Predictor (`vjepa2_ac_droid`).
   - **DINO-WM (Meta FAIR):** DINOv2 ViT-S/14 ($224 \times 224$) + 6-Layer ViTPredictor + CEM Planning.
   - **Demo-JEPA:** V-JEPA 2.1 ViT-Giant + Dreamer Predictor + Action-Conditioned CEM Latent Planning.
   - **OSVI-WM:** ResNet + Autoregressive Transformer + Differentiable Spatial Softmax.
   - **VILMA Baseline:** Classical YOLOv8x + MediaPipe 21-Hand 3D tracking + GMM + DMP baseline.
3. **Hardware Grounding & 3D Visualizer:** Synchronized trajectory visualizer showing how abstract latent forecasts translate into physical robot paths (3D Cartesian coordinates and 7-DoF joint deltas).
4. **Interactive Mathematical Sandboxes:** Experiment with differentiable spatial softmax formulas, token attention distributions, and cross-attention matching in real time.

---

## 🏗️ System Architecture

```mermaid
graph TD
    classDef ui fill:#1e1b4b,stroke:#818cf8,stroke-width:2px,color:#f8fafc;
    classDef core fill:#064e3b,stroke:#34d399,stroke-width:1px,color:#f8fafc;
    classDef model fill:#701a75,stroke:#f472b6,stroke-width:1px,color:#f8fafc;

    UI[🖥️ Streamlit Interactive UI / app.py] --> Manager[🧠 State & Debugger Manager: core/manager.py]
    Manager --> Base[🔌 Abstract Backend Plugin: core/types.py]
    
    Base --> LEWM[⚡ LeWorldModel Backend: backends/lewm/]
    Base --> VJEPA2[🎬 V-JEPA 2 AC Backend: backends/vjepa2_ac/]
    Base --> OSVI[📍 OSVI-WM Backend: backends/osvi/]
    Base --> JEPA[🧠 Demo-JEPA Backend: backends/jepa/]
    Base --> DINO[🦕 DINO-WM Backend: backends/dino_wm/]
    Base --> JEPA3[🧠 JEPA-WM DINOv3 Backend: backends/jepa_wm/]
    Base --> VILMA[📊 VILMA Backend: backends/vilma/]

    LEWM --> Vis[📊 Visualizers & 3D Plots: visualizers/plots.py]
    VJEPA2 --> Vis
    OSVI --> Vis
    JEPA --> Vis
    DINO --> Vis
    JEPA3 --> Vis
    VILMA --> Vis
    Vis --> UI

    class UI ui;
    class Manager,Base core;
    class LEWM,VJEPA2,OSVI,JEPA,DINO,JEPA3,VILMA,Vis model;
```

---

## 🔌 Pluggable Architecture

The toolkit uses an extensible plugin architecture (`BaseModelBackend`). You can integrate any new world model (e.g., FastWAM, DreamerV3, Video Diffusion) in three steps:

1. Subclass `BaseModelBackend` in `backends/your_model/` and implement `load_model`, `load_trajectory`, and `run_inference`.
2. Register the backend in `core/manager.py`.
3. Add the model to the selector in `app.py`.

---

## 🛠️ Installation & Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/vivek-v-ingle/Visual-World-Model-Explorer.git
cd Visual-World-Model-Explorer
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the application
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## 📂 Repository Structure

```text
Visual-World-Model-Explorer/
├── app.py                      # Main entry point & model-isolated dashboard
├── backends/
│   ├── lewm/                   # LeWorldModel (ViT-Tiny/16 + ARPredictor + SIGReg) backend
│   ├── vjepa2_ac/              # V-JEPA 2 AC (ViT-G/16 1B + 24L AC) backend
│   ├── dino_wm/                # DINO-WM (DINOv2 ViT-S/14) backend
│   ├── jepa_wm/                # JEPA-WM (DINOv3 ViT-L/16) backend
│   ├── jepa/                   # Demo-JEPA backend implementation
│   ├── osvi/                   # OSVI-WM backend implementation
│   └── vilma/                  # VILMA 3D tracking baseline backend
├── core/
│   ├── manager.py              # Central session state & debugger manager
│   ├── types.py                # Abstract BaseModelBackend definition
│   ├── robot_adapter.py        # Robot kinematics & coordinate transformers
│   └── explanations.py         # Mathematical equations & documentation
├── views/                      # Individual neural network debugger & analysis stages
├── visualizers/
│   └── plots.py                # Plotly 3D trajectory & attention heatmap visualizers
├── widgets/                    # Interactive web components (3D sync viewer)
├── tests/                      # Automated verification tests
└── assets/                     # Sample demonstration trajectories
```

---

## 📚 Citations & Academic References

```bibtex
@inproceedings{osviwm2025,
  title={OSVI-WM: One-Shot Visual Imitation for Unseen Tasks using World-Model-Guided Trajectory Generation},
  author={OSVI-WM Contributors},
  booktitle={NeurIPS},
  year={2025}
}

@article{jepa2024,
  title={V-JEPA: Video Joint-Embedding Predictive Architecture},
  author={Assran, Mahmoud and Duval, Quentin and Misra, Ishan and Bojanowski, Piotr and Vincent, Pascal and Rabbat, Michael and LeCun, Yann and Ballas, Nicolas},
  journal={arXiv preprint arXiv:2404.08471},
  year={2024}
}
```

---

## 📄 License
Apache-2.0 License. Open source and free for research and education.
