import json
import random
import argparse
from pathlib import Path

def train(seed: int, size: int):
    random.seed(seed)

    data = [random.randint(0,100) for _ in range(size)]
    mean_value = sum(data) / len(data)

     
    print("Training complete.")
    print("Seed:", seed)
    print("Mean", mean_value)

    results = {
        "seed": seed,
        "size": size,
        "mean": mean_value,
        "data": data, 
    }

    output_dir = Path("models")
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / f"run_seed_{seed}_size_{size}.json"

    with open(output_file, "w") as f:
        json.dump(results,f,indent=4)

    print(f"Results saved to {output_file}")    

if __name__== "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=10)

    args = parser.parse_args()

    train(seed=args.seed, size=args.size)