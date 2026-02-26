import json
import random
import argparse
from pathlib import Path

def train(seed: int):
    input_path = Path("data/processed.txt")

    with open(input_path,"r") as f:
        numbers = [int(line.strip()) for line in f.readlines()]

    mean_value = sum(numbers) / len(numbers) + 1

     
    
    results = {
        "seed": seed,
        "mean": mean_value,
        "data": numbers, 
    }

    output_path = Path("models/run.json")

    with open(output_path, "w") as f:
        json.dump(results,f,indent=4)


    print("Training complete.")
    print("Mean", mean_value)
    

if __name__== "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(seed=args.seed)