import importlib
import subprocess
import sys

required_packages = {
    "torch": "torch",
    "torchvision": "torchvision",
    "torchaudio": "torchaudio",
    "torch_geometric": "torch-geometric",
    "torch_scatter": "torch-scatter",
    "torch_sparse": "torch-sparse",
    "torch_cluster": "torch-cluster",
    "torch_spline_conv": "torch-spline-conv",
    "pandas": "pandas",
    "numpy": "numpy",
    "sklearn": "scikit-learn",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "networkx": "networkx",
    "tqdm": "tqdm",
    "joblib": "joblib",
    "scipy": "scipy",
    "yaml": "pyyaml"
}

def install(package_name):
    print(f"[INFO] Installing {package_name}...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])

for import_name, pip_name in required_packages.items():
    try:
        importlib.import_module(import_name)
        print(f"[OK] {import_name} already installed")
    except ImportError:
        install(pip_name)

print("\nAll dependencies checked.")