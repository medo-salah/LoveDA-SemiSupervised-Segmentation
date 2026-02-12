import json

notebook_path = 'c:/Users/Asus/projects_2026/Project/Segmentation_prob.ipynb'

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Update cell 1 (Installation command)
nb['cells'][0]['source'] = [
    "#pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121"
]

# Update cell 4 (GPU Check & Configuration)
gpu_check_code = [
    "import torch\n",
    "\n",
    "# Device configuration\n",
    "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
    "print(f\"Using device: {device}\")\n",
    "\n",
    "if torch.cuda.is_available():\n",
    "    print(f\"GPU: {torch.cuda.get_device_name(0)}\")\n",
    "    print(f\"CUDA Version: {torch.version.cuda}\")\n",
    "    print(f\"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB\")\n",
    "    \n",
    "    # Optimize for limited VRAM (4GB)\n",
    "    torch.cuda.empty_cache()\n",
    "    # Enable TF32 for better performance on RTX 30 series\n",
    "    torch.backends.cuda.matmul.allow_tf32 = True\n",
    "    torch.backends.cudnn.allow_tf32 = True\n",
    "else:\n",
    "    print(\"GPU not found, training will be slow.\")\n"
]

# Find the cell with the GPU check code
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        source = "".join(cell['source'])
        if "torch.cuda.is_available()" in source and "GPU not found" in source:
            cell['source'] = gpu_check_code
            break

with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Notebook updated successfully.")
