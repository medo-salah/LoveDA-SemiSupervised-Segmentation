import json

notebook_path = 'c:/Users/Asus/projects_2026/Project/Segmentation_prob.ipynb'
output_path = 'c:/Users/Asus/projects_2026/Project/raw_script.py'

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

code_cells = []
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        source = "".join(cell['source'])
        if source.strip():
            code_cells.append(source)

with open(output_path, 'w', encoding='utf-8') as f:
    for i, code in enumerate(code_cells):
        f.write(f"# %% Cell {i+1}\n")
        f.write(code)
        f.write("\n\n")

print(f"Extracted {len(code_cells)} cells to {output_path}")
