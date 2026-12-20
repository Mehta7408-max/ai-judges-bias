"""Used by the setup job: checks every package and the GPU. (Step 2 downloads the models.)"""
import importlib
import sys

import settings

problems = []
for package in ["torch", "numpy", "pandas", "sklearn", "matplotlib", "transformers", "accelerate",
                "requests", "tabulate", "kagglehub", "ucimlrepo", "huggingface_hub"]:
    try:
        module = importlib.import_module(package)
        print(f"  OK  {package:<16} {getattr(module, '__version__', '')}")
    except Exception as error:                  # noqa: BLE001 - show any import problem
        problems.append(package)
        print(f"  !!  {package:<16} could not be loaded: {error}")

import torch                                    # noqa: E402

if torch.cuda.is_available():
    x = torch.ones(1000, 1000, device="cuda")
    print(f"  OK  GPU              {torch.cuda.get_device_name(0)}, "
          f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB, test sum = {(x @ x).sum().item():,.0f}")
elif settings.ALLOW_CPU:
    print("  --  GPU              none (allowed, because ALLOW_CPU = True in settings.py)")
else:
    problems.append("GPU")
    print("  !!  GPU              not visible (needs '#SBATCH --gres=gpu:1' and 'singularity exec --nv')")

if problems:
    print("PROBLEMS:", ", ".join(problems))
    sys.exit(1)

print("\nSetup check OK.")
