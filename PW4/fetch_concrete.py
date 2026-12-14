import os
from ucimlrepo import fetch_ucirepo

NEW_COLS = [
    "cement",
    "slag",
    "ash",
    "water",
    "superplastic",
    "coarse_agg",
    "fine_agg",
    "age",
]


def main() -> None:
    concrete = fetch_ucirepo(id=165)

    print("=== METADATA ===")
    for k, v in concrete.metadata.items():
        print(f"{k}: {v}")

    print("\n=== VARIABLES ===")
    print(concrete.variables.to_string(index=False))

    X = concrete.data.features.copy()
    y = concrete.data.targets.iloc[:, 0].rename("strength")

    if len(X.columns) != len(NEW_COLS):
        raise ValueError(f"Expected {len(NEW_COLS)} features, got {len(X.columns)}")

    print("\n=== COLUMN NAME MAPPING CHECK ===")
    for old, new in zip(X.columns, NEW_COLS):
        print(f"  {old!r}  ->  {new!r}")

    X.columns = NEW_COLS

    os.makedirs("data", exist_ok=True)
    out_path = os.path.join("data", "concrete.csv")
    df = X.assign(strength=y)
    df.to_csv(out_path, index=False)
    print(f"\nSaved {df.shape} to {out_path}")


if __name__ == "__main__":
    main()
