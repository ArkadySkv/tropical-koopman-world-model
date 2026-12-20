import json
import os

os.makedirs("notebooks", exist_ok=True)

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Tropical Minkowski World Models & Simplicial Swarm Planning\n",
                "\n",
                "Interactive reproduction notebook for our custom lock-free `FP16` CUDA kernel (`csrc/tropical_v3_fused.cu`) and `nuPlan-mini` SOTA benchmarks (5,120 scenarios, 3.0s horizon @ 10Hz)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import sys\n",
                "sys.path.insert(0, os.path.abspath('..'))\n",
                "\n",
                "from scripts.train_approach_d_plus import main as run_approach_d_plus\n",
                "run_approach_d_plus()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from IPython.display import Image, display\n",
                "display(Image(filename='../paper/figures/fig1_pareto_latency_accuracy.png'))\n",
                "display(Image(filename='../paper/figures/fig2_ablation_negative_controls.png'))"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.12"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open("notebooks/01_tropical_minkowski_world_model.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("Clean notebook saved to notebooks/01_tropical_minkowski_world_model.ipynb!")
