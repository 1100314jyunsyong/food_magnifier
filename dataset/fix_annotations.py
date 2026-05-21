# fix_annotations.py
from pathlib import Path
from project_paths import project_path

LABEL_DIR = project_path('dataset', 'labes')
fixed = 0
skipped = 0

for lbl in LABEL_DIR.glob('*.txt'):
    if lbl.name == 'classes.txt':
        continue

    lines = open(lbl).readlines()
    new_lines = []
    changed = False

    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            skipped += 1
            continue  # 格式不對的行直接丟掉

        cls, cx, cy, bw, bh = map(float, parts)

        # 夾回合法範圍
        cx = max(0.0, min(1.0, cx))
        cy = max(0.0, min(1.0, cy))
        bw = max(0.001, min(1.0, bw))
        bh = max(0.001, min(1.0, bh))

        # 確保 bbox 不超出圖片右/下邊界
        if cx + bw/2 > 1.0: bw = 2 * (1.0 - cx)
        if cy + bh/2 > 1.0: bh = 2 * (1.0 - cy)

        new_lines.append(f'{int(cls)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n')
        if [cx, cy, bw, bh] != list(map(float, parts[1:])):
            changed = True

    if changed:
        open(lbl, 'w').writelines(new_lines)
        fixed += 1

print(f'✅ 修復完成：共修正 {fixed} 個檔案，跳過格式錯誤行 {skipped} 筆')
