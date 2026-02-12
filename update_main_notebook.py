import json
import os

notebook_path = 'c:/Users/Asus/projects_2026/Project/main.ipynb'
with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# The cell content we are looking for is mostly:
# if __name__ == '__main__':
#     history, model, val_loader = run_training()

target_cell_idx = -1
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        source = "".join(cell['source'])
        if "run_training()" in source and "if __name__" in source:
            target_cell_idx = i
            break

if target_cell_idx != -1:
    print(f"Found cell at index {target_cell_idx}")
    
    new_source = [
        "import os\n",
        "import json\n",
        "import torch\n",
        "from src import config\n",
        "from src.model import get_model\n",
        "from src.dataset import LoveDADataset, get_val_transforms\n",
        "from torch.utils.data import DataLoader\n",
        "\n",
        "model_path = os.path.join(\"models\", \"best_model.pth\")\n",
        "history_path = os.path.join(\"models\", \"history.json\")\n",
        "\n",
        "if os.path.exists(model_path) and os.path.exists(history_path):\n",
        "    print(\"Loading pre-trained model and history to save time...\")\n",
        "    \n",
        "    # Load Model\n",
        "    model = get_model(num_classes=config.NUM_CLASSES)\n",
        "    model.load_state_dict(torch.load(model_path, map_location=config.DEVICE))\n",
        "    model.to(config.DEVICE)\n",
        "    \n",
        "    # Load History\n",
        "    with open(history_path, 'r') as f:\n",
        "        history = json.load(f)\n",
        "        \n",
        "    # Recreate Val Loader (needed for evaluation later)\n",
        "    val_dataset = LoveDADataset(\n",
        "        mode='Val', \n",
        "        transform=get_val_transforms(config.IMAGE_SIZE),\n",
        "        point_ratio=config.POINT_RATIO\n",
        "    )\n",
        "    val_loader = DataLoader(\n",
        "        val_dataset, \n",
        "        batch_size=config.BATCH_SIZE, \n",
        "        shuffle=False, \n",
        "        num_workers=config.NUM_WORKERS,\n",
        "        pin_memory=True\n",
        "    )\n",
        "    \n",
        "else:\n",
        "    if __name__ == '__main__':\n",
        "        history, model, val_loader = run_training()\n"
    ]
    
    nb['cells'][target_cell_idx]['source'] = new_source
    
    with open(notebook_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print("Updated main.ipynb successfully.")
else:
    print("Could not find the target cell in main.ipynb.")
