import numpy as np
import os

excluded = {"J", "Z", "space", "del", "nothing"}
train_dir = "kaggle_asl_dataset/asl_alphabet_train/asl_alphabet_train"
classes = sorted([
    d for d in os.listdir(train_dir)
    if os.path.isdir(os.path.join(train_dir, d)) and d not in excluded
])

# Load confusion matrices for Model C (No LBP?) and D (With LBP?)
cm_c = np.load("results/confusion_C_controlled.npy")
cm_d = np.load("results/confusion_D_controlled.npy")

def get_acc(cm, class_idx):
    total = cm[class_idx].sum()
    correct = cm[class_idx, class_idx]
    return correct / total if total > 0 else 0

hard_letters = ["A", "V", "R"]

print(f"{'Letter':<10} | {'Model C Accuracy':<20} | {'Model D Accuracy':<20} | {'Improvement':<20}")
print("-" * 75)

for letter in hard_letters:
    idx = classes.index(letter)
    acc_c = get_acc(cm_c, idx)
    acc_d = get_acc(cm_d, idx)
    improvement = acc_d - acc_c
    print(f"{letter:<10} | {acc_c*100:^18.1f}% | {acc_d*100:^18.1f}% | {improvement*100:>+18.1f}%")
