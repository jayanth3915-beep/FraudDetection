import argparse
import subprocess
import sys
import os

def main():
    parser = argparse.ArgumentParser(description="Run full Fraud Detection pipeline and dashboard.")
    parser.add_argument("--data", required=True, help="Path to the custom dataset CSV file")
    parser.add_argument("--target", default="is_fraud", help="Target column name (default: is_fraud)")
    parser.add_argument("--no-eda", action="store_true", help="Skip EDA report generation")
    parser.add_argument("--no-anomaly", action="store_true", help="Skip Anomaly Detection")
    args = parser.parse_args()

    dataset_path = args.data

    if not os.path.exists(dataset_path):
        print(f"❌ Error: Dataset file '{dataset_path}' not found.")
        sys.exit(1)

    print(f"\n========================================================")
    print(f"  🚀 STARTING END-TO-END PIPELINE: {dataset_path}")
    print(f"========================================================\n")
    
    # 1. Run the ML Pipeline (main.py)
    print("⏳ [1/2] Processing data, training models, and generating plots...")
    
    main_cmd = [sys.executable, "main.py", "--data", dataset_path, "--target", args.target]
    if args.no_eda: main_cmd.append("--no-eda")
    if args.no_anomaly: main_cmd.append("--no-anomaly")

    result = subprocess.run(main_cmd)
    
    if result.returncode != 0:
        print("\n❌ Pipeline failed during training. Please check the errors above.")
        sys.exit(1)
        
    print("\n✅ Pipeline completed successfully!")
    
    # 2. Run the Dashboard (dashboard/app.py)
    print("\n⏳ [2/2] Starting Interactive Dashboard...")
    dash_cmd = [sys.executable, "dashboard/app.py", "--data", dataset_path]
    
    try:
        subprocess.run(dash_cmd)
    except KeyboardInterrupt:
        print("\n🛑 Dashboard stopped.")

if __name__ == "__main__":
    main()
