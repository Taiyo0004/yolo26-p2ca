import subprocess
import sys


def run_step(script_path):
    print()
    print("========================================")
    print("Running:", script_path)
    print("========================================")
    result = subprocess.run([sys.executable, script_path])
    if result.returncode != 0:
        print("Step failed:", script_path)
        sys.exit(result.returncode)


def main():
    run_step("scripts/download_coco.py")
    run_step("scripts/download_bdd100k.py")
    run_step("scripts/clean_dataset.py")
    run_step("scripts/check_dataset.py")
    print()
    print("All datasets downloaded, cleaned, and verified.")
    print("Next step: python train.py")


if __name__ == "__main__":
    main()
