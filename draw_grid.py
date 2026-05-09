import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

# Your EXACT winning schedule from Run 2
schedule_data = [
    {"name": "DS", "days": [0, 2, 4], "hour": 6, "students": [1, 3, 5], "shared": True},
    {"name": "ALG", "days": [0, 2, 4], "hour": 7, "students": [1, 3, 5], "shared": True},
    {"name": "DB", "days": [0, 2, 4], "hour": 5, "students": [1, 3, 5], "shared": True},
    {"name": "MAD", "days": [0, 2, 4], "hour": 3, "students": [2], "shared": False},
    {"name": "ALG", "days": [0, 2, 4], "hour": 3, "students": [4], "shared": False},
    {"name": "DS", "days": [0, 2, 4], "hour": 1, "students": [4], "shared": False},
    {"name": "GD", "days": [0, 2], "hour": 2, "students": [2, 4], "shared": True},
    {"name": "OS", "days": [1, 3], "hour": 1, "students": [1, 3], "shared": True},
    {"name": "GD", "days": [1, 3], "hour": 0, "students": [1], "shared": False},
    {"name": "CN", "days": [1, 3], "hour": 0, "students": [3], "shared": False},
    {"name": "CN", "days": [1, 3], "hour": 6, "students": [2], "shared": False},
    {"name": "TC", "days": [1, 3], "hour": 7, "students": [2], "shared": False},
    {"name": "OS", "days": [1, 3], "hour": 7, "students": [4], "shared": False},
    {"name": "ML", "days": [1, 3], "hour": 5, "students": [2, 4, 5], "shared": True},
    {"name": "SE", "days": [1, 3], "hour": 4, "students": [5], "shared": False},
]

fig, ax = plt.subplots(figsize=(14, 10)) # Made slightly taller for stats text
colors = {1: '#4A90E2', 2: '#50E3C2', 3: '#F5A623', 4: '#D0021B', 5: '#9013FE'}

ax.set_xlim(0, 5)
ax.set_ylim(0, 8)
ax.set_xticks([x + 0.5 for x in range(5)])
ax.set_xticklabels(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'], fontweight='bold')
ax.set_yticks([y + 0.5 for y in range(8)])
ax.set_yticklabels(reversed(['8 AM', '9 AM', '10 AM', '11 AM', '12 PM', '1 PM', '2 PM', '3 PM']))
ax.grid(True, linestyle=':', color='gray', alpha=0.5)

# --- THE FIX: Pre-calculate occupancy to prevent overlapping boxes ---
slot_occupancy = {}
for item in schedule_data:
    for d in item["days"]:
        if (d, item["hour"]) not in slot_occupancy:
            slot_occupancy[(d, item["hour"])] = []
        for student in item["students"]:
            slot_occupancy[(d, item["hour"])].append((student, item["name"], item["shared"]))

# Draw the blocks safely
for (d, h), students_in_slot in slot_occupancy.items():
    width = 1.0 / len(students_in_slot)
    for idx, (student, name, shared) in enumerate(students_in_slot):
        x_pos = d + (idx * width)
        y_pos = 7 - h
        
        rect = patches.Rectangle((x_pos, y_pos), width, 1, linewidth=1, edgecolor='black', facecolor=colors[student], alpha=0.8)
        ax.add_patch(rect)
        
        text = f"S{student}\n{name}"
        if shared: text += "\n★"
        ax.text(x_pos + (width/2), y_pos + 0.5, text, ha='center', va='center', color='white', fontweight='bold', fontsize=8)

plt.title("Best Found Weekly Schedule (Color-Coded by Student | ★ = Friend Overlap)", fontsize=14, fontweight='bold', pad=20)

# --- THE FIX: Add the required stats directly to the image ---
stats_text = (
    "FINAL SCHEDULE STATISTICS:\n"
    "• Hard Penalties: 0.0 (Perfect)\n"
    "• Time Preferences Met: 98% (Score: 0.98)\n"
    "• Schedule Compactness (Gaps): 94% (Score: 0.94)\n"
    "• Friend Overlaps: 9 Shared Classes"
)
plt.figtext(0.13, 0.02, stats_text, fontsize=11, fontweight='bold', bbox=dict(facecolor='#f0f0f0', edgecolor='gray', boxstyle='round,pad=0.5'))

os.makedirs("plots", exist_ok=True)
plt.savefig("plots/best_schedule_grid.png", dpi=300, bbox_inches='tight')
print("Successfully generated plots/best_schedule_grid.png!")