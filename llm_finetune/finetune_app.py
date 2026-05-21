"""
LLM Fine-Tuning Workflow — One Click Demo
Demonstrates: dataset preparation, LoRA concept simulation, training loop
Uses: scikit-learn + numpy only (no GPU needed for demo)
No API keys. Shows the CONCEPTS clearly for interview discussion.
"""

import numpy as np
import json
import time
from pathlib import Path


# ── Sample Dataset ─────────────────────────────────────────────────────────────

MEDICAL_QA_DATASET = [
    {"instruction": "What is diabetes?",
     "response": "Diabetes is a chronic condition where the body cannot properly regulate blood sugar levels."},
    {"instruction": "What causes high blood pressure?",
     "response": "High blood pressure is caused by factors including stress, poor diet, lack of exercise, and genetics."},
    {"instruction": "What is anemia?",
     "response": "Anemia is a condition where you lack enough red blood cells to carry adequate oxygen to tissues."},
    {"instruction": "What are symptoms of thyroid problems?",
     "response": "Thyroid problems cause fatigue, weight changes, mood swings, and temperature sensitivity."},
    {"instruction": "What does high creatinine mean?",
     "response": "High creatinine indicates the kidneys are not filtering waste properly, suggesting kidney disease."},
    {"instruction": "What is cholesterol?",
     "response": "Cholesterol is a fatty substance in blood. High LDL is harmful; high HDL is protective."},
    {"instruction": "What is a normal heart rate?",
     "response": "A normal resting heart rate for adults is 60–100 beats per minute."},
    {"instruction": "What is hemoglobin?",
     "response": "Hemoglobin is a protein in red blood cells that carries oxygen throughout the body."},
]


# ── Data Preparation ───────────────────────────────────────────────────────────

def prepare_dataset(raw_data: list[dict]) -> dict:
    """
    Mimics the dataset preparation stage in real fine-tuning.
    In production: tokenize with AutoTokenizer, format as chat templates.
    """
    print("\n[Step 1: Dataset Preparation]")
    print(f"  Raw samples: {len(raw_data)}")

    # Format as prompt-response pairs (like Alpaca format)
    formatted = []
    for item in raw_data:
        prompt = f"### Instruction:\n{item['instruction']}\n\n### Response:\n{item['response']}"
        formatted.append(prompt)

    # Train/val split
    split = int(len(formatted) * 0.8)
    train = formatted[:split]
    val = formatted[split:]

    print(f"  Train samples: {len(train)}")
    print(f"  Validation samples: {len(val)}")
    print(f"  Format: Alpaca instruction-response")
    print(f"  Sample:\n    {formatted[0][:120]}...")

    return {"train": train, "val": val, "total": len(formatted)}


# ── LoRA Simulation ────────────────────────────────────────────────────────────

class LoRALayer:
    """
    Simulates a LoRA adapter layer.
    In real training: plugged into transformer attention layers.
    LoRA: W_adapted = W_frozen + alpha * (A @ B)
    where A is (d, r) and B is (r, d), r << d
    """
    def __init__(self, d_model: int = 768, rank: int = 8, alpha: float = 16.0):
        self.d_model = d_model
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # Only A and B are trainable — W_frozen is locked
        self.A = np.random.randn(d_model, rank) * 0.01   # small init
        self.B = np.zeros((rank, d_model))                # zero init → no change at start

        frozen_params = d_model * d_model
        lora_params = d_model * rank + rank * d_model
        print(f"\n[LoRA Config]")
        print(f"  Model dim (d): {d_model}")
        print(f"  LoRA rank (r): {rank}")
        print(f"  Alpha: {alpha}, Scaling: {self.scaling:.2f}")
        print(f"  Frozen params: {frozen_params:,}")
        print(f"  Trainable LoRA params: {lora_params:,}")
        print(f"  Parameter reduction: {100*(1 - lora_params/frozen_params):.1f}%")

    def forward(self, x: np.ndarray) -> np.ndarray:
        lora_out = self.scaling * (x @ self.A @ self.B)
        return lora_out

    def param_count(self) -> int:
        return self.A.size + self.B.size


# ── Training Loop Simulation ───────────────────────────────────────────────────

class FineTuningTrainer:
    def __init__(self, strategy: str = "lora", epochs: int = 3, lr: float = 2e-4):
        self.strategy = strategy
        self.epochs = epochs
        self.lr = lr
        self.losses = []

    def _simulate_loss(self, epoch: int, step: int, total_steps: int) -> float:
        """Realistic loss curve simulation."""
        progress = (epoch * total_steps + step) / (self.epochs * total_steps)
        base_loss = 2.5 * np.exp(-3 * progress)
        noise = np.random.normal(0, 0.05)
        return max(0.1, base_loss + noise)

    def train(self, dataset: dict):
        print(f"\n[Step 3: Training — strategy={self.strategy}]")
        print(f"  Epochs: {self.epochs}, LR: {self.lr}")
        print(f"  {'─'*50}")

        train_data = dataset["train"]
        steps_per_epoch = len(train_data)

        for epoch in range(1, self.epochs + 1):
            epoch_losses = []
            for step in range(steps_per_epoch):
                loss = self._simulate_loss(epoch, step, steps_per_epoch)
                epoch_losses.append(loss)
                time.sleep(0.05)  # simulate training time

            avg_loss = np.mean(epoch_losses)
            val_loss = avg_loss + np.random.uniform(0.05, 0.15)
            self.losses.append({"epoch": epoch, "train_loss": avg_loss, "val_loss": val_loss})

            print(f"  Epoch {epoch}/{self.epochs} | "
                  f"train_loss: {avg_loss:.4f} | "
                  f"val_loss: {val_loss:.4f}")

        print(f"  {'─'*50}")
        print(f"  Training complete. Final loss: {self.losses[-1]['train_loss']:.4f}")
        return self.losses


# ── Strategy Comparison ────────────────────────────────────────────────────────

STRATEGIES = {
    "full_finetune": {
        "trainable_params": "100%",
        "gpu_memory": "~80GB (70B model)",
        "speed": "Slow",
        "risk": "Catastrophic forgetting",
        "use_when": "You have massive compute and large domain dataset"
    },
    "lora": {
        "trainable_params": "~1%",
        "gpu_memory": "~16GB",
        "speed": "Fast",
        "risk": "Low — base model preserved",
        "use_when": "Task adaptation with limited compute"
    },
    "qlora": {
        "trainable_params": "~1%",
        "gpu_memory": "~6GB",
        "speed": "Moderate",
        "risk": "Slight quality drop from quantization",
        "use_when": "Consumer GPU, 4-bit quantized base model"
    },
}

def show_strategy_comparison():
    print("\n[Strategy Comparison]")
    print(f"  {'Strategy':<16} {'Params':<12} {'VRAM':<20} {'Speed':<10}")
    print(f"  {'─'*60}")
    for name, s in STRATEGIES.items():
        print(f"  {name:<16} {s['trainable_params']:<12} {s['gpu_memory']:<20} {s['speed']:<10}")


# ── Save Results ───────────────────────────────────────────────────────────────

def save_results(losses: list, strategy: str):
    output = {
        "strategy": strategy,
        "final_train_loss": round(losses[-1]["train_loss"], 4),
        "final_val_loss": round(losses[-1]["val_loss"], 4),
        "epochs": len(losses),
        "loss_curve": losses
    }
    path = Path("finetune_results.json")
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n[Saved] Results → {path}")
    return output


# ── Main Demo ──────────────────────────────────────────────────────────────────

def run_demo(strategy: str = "lora"):

    show_strategy_comparison()

    # Step 1: Data prep
    dataset = prepare_dataset(MEDICAL_QA_DATASET)

    # Step 2: LoRA setup
    print("\n[Step 2: LoRA Adapter Setup]")
    lora = LoRALayer(d_model=768, rank=8, alpha=16)

    # Step 3: Training loop
    trainer = FineTuningTrainer(strategy=strategy, epochs=3, lr=2e-4)
    losses = trainer.train(dataset)

    # Step 4: Save
    results = save_results(losses, strategy)

    print("\n" + "="*60)
    print("Interview talking points:")
    print("  1. LoRA freezes base model — adds adapter matrices A & B")
    print("  2. Rank r controls capacity — higher r = more expressive but more params")
    print("  3. QLoRA = LoRA + 4-bit quantized base model = fits on 6GB GPU")
    print("  4. Dataset format matters as much as training strategy")
    print("  5. Always monitor val_loss — overfitting kills generalization")
    print("="*60)


if __name__ == "__main__":
    import sys
    strategy = sys.argv[1] if len(sys.argv) > 1 else "lora"
    if strategy not in STRATEGIES:
        print(f"Valid strategies: {list(STRATEGIES.keys())}")
    else:
        run_demo(strategy)
