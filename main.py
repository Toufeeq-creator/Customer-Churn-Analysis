"""End-to-end Customer Churn Analysis pipeline."""

from pathlib import Path

from src.data import generate_churn_data
from src.model import train_model


def main() -> None:
    base_dir = Path(__file__).parent
    data_dir = base_dir / "data"
    output_dir = base_dir / "output"

    data_dir.mkdir(exist_ok=True)

    print("=" * 50)
    print("Customer Churn Analysis")
    print("=" * 50)

    print("\n[1/4] Generating synthetic customer data...")
    df = generate_churn_data(n_samples=2000)
    data_path = data_dir / "customers.csv"
    df.to_csv(data_path, index=False)
    print(f"      Saved {len(df)} records -> {data_path}")

    print("\n[2/4] Dataset overview")
    print(f"      Churn rate: {df['churned'].mean():.1%}")
    print(f"      Avg tenure: {df['tenure_months'].mean():.1f} months")
    print(f"      Avg monthly charges: ${df['monthly_charges'].mean():.2f}")

    print("\n[3/4] Training Random Forest model...")
    metrics = train_model(df, output_dir)

    print("\n[4/4] Results")
    print(f"      Accuracy:  {metrics['accuracy']:.3f}")
    print(f"      ROC-AUC:   {metrics['roc_auc']:.3f}")
    print(f"      Train/Test: {metrics['train_size']}/{metrics['test_size']}")
    print("\nClassification Report:")
    print(metrics["classification_report"])
    print(f"\nArtifacts saved to: {output_dir}")
    print("  - churn_model.joblib")
    print("  - model_evaluation.png")
    print("  - churn_by_contract.png")
    print("\nDone!")


if __name__ == "__main__":
    main()
