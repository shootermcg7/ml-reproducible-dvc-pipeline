from pathlib import Path

def preprocesses():
    input_path = Path("data/raw.txt")
    output_path = Path("data/processed.txt")

    with open(input_path,"r") as f:
        numbers = [int(line.strip()) for line in f.readlines()]

    # Simple transformation: multiply by 2
    processed = [n * 2 for n in numbers]

    with open(output_path,"w") as f:
        for n in processed:
            f.write(f"{n}\n")

    print("Preprocessing complete.")
    print("Processed data saved to data/processed.txt")

if __name__ == "__main__":
    preprocesses()