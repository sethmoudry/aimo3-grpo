#!/usr/bin/env python3
"""Generate all figures for the AIMO3 writeup from training artifacts."""

import csv
import math
from pathlib import Path
from collections import Counter

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.rcParams['figure.dpi'] = 150
    matplotlib.rcParams['savefig.dpi'] = 150
    matplotlib.rcParams['font.size'] = 10
except ImportError:
    print("pip install matplotlib")
    exit(1)

RESULTS = Path(__file__).parent.parent / "results"
OUTDIR = Path(__file__).parent
OUTDIR.mkdir(exist_ok=True)


def load_loss_curves():
    curves = {}
    for f in sorted(RESULTS.glob("loss_curve_v*.csv")):
        ver = f.stem.replace("loss_curve_", "")
        rows = []
        with open(f) as fh:
            for row in csv.DictReader(fh):
                rows.append({k: float(v) for k, v in row.items()})
        if rows:
            curves[ver] = rows
    return curves


def load_eval_logs():
    logs = {}
    for f in sorted(RESULTS.glob("eval_log_v*.csv")):
        ver = f.stem.replace("eval_log_", "")
        rows = []
        with open(f) as fh:
            for row in csv.DictReader(fh):
                rows.append(row)
        if rows:
            logs[ver] = rows
    return logs


def fig1_pass_at_k():
    fig, ax = plt.subplots(figsize=(8, 5))
    K_vals = range(1, 65)
    for p, color, label in [
        (0.25, '#2ecc71', 'p=25%'),
        (0.10, '#3498db', 'p=10%'),
        (0.05, '#e67e22', 'p=5%'),
        (0.02, '#e74c3c', 'p=2%'),
    ]:
        pass_k = [1 - (1 - p)**k for k in K_vals]
        ax.plot(K_vals, [x * 100 for x in pass_k], color=color, linewidth=2, label=label)
    ax.axvline(x=8, color='gray', linestyle='--', alpha=0.5, label='K=8 (competition)')
    ax.set_xlabel('K (number of attempts)')
    ax.set_ylabel('Pass@K (%)')
    ax.set_title('Pass@K as a function of per-attempt success probability')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, 64)
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(OUTDIR / 'fig1_pass_at_k.png')
    plt.close()
    print("  fig1_pass_at_k.png")


def fig2_learning_curves(curves):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))
    colors = list(plt.colormaps['tab10'].colors)
    for i, (ver, rows) in enumerate(sorted(curves.items())):
        steps = [r['step'] for r in rows]
        color = colors[i % len(colors)]
        ax1.plot(steps, [r['loss'] for r in rows], color=color, alpha=0.7, label=ver, linewidth=1.2)
        ax2.plot(steps, [r['reward'] for r in rows], color=color, alpha=0.7, label=ver, linewidth=1.2)
        ax3.plot(steps, [r['tokens'] for r in rows], color=color, alpha=0.7, label=ver, linewidth=1.2)
    ax1.set_xlabel('Step'); ax1.set_ylabel('Loss'); ax1.set_title('Training Loss')
    ax2.set_xlabel('Step'); ax2.set_ylabel('Mean Reward'); ax2.set_title('Mean Reward')
    ax3.set_xlabel('Step'); ax3.set_ylabel('Mean Tokens'); ax3.set_title('Mean Tokens/Rollout')
    for ax in [ax1, ax2, ax3]:
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    fig.suptitle(f'Training metrics across {len(curves)} GRPO variants', fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTDIR / 'fig2_learning_curves.png')
    plt.close()
    print("  fig2_learning_curves.png")


def fig3_pareto(curves):
    fig, ax = plt.subplots(figsize=(8, 6))
    version_info = {
        'v3': ('Length penalty', '#e74c3c'),
        'v4': ('Shaped reward', '#e67e22'),
        'v5': ('Pure accuracy', '#2ecc71'),
        'v5lr': ('Higher LR', '#27ae60'),
        'v7': ('Mean-length', '#9b59b6'),
        'v8': ('KL-penalized', '#3498db'),
        'v9': ('Difficulty-weighted', '#1abc9c'),
        'v10': ('KL β=0.01', '#2980b9'),
        'v11': ('KL strong', '#8e44ad'),
    }
    for ver, rows in curves.items():
        info = version_info.get(ver, (ver, 'gray'))
        avg_reward = sum(r['reward'] for r in rows) / len(rows)
        avg_tokens = sum(r['tokens'] for r in rows) / len(rows)
        ax.scatter(avg_tokens, avg_reward, s=120, color=info[1], zorder=5, edgecolors='black', linewidth=0.5)
        ax.annotate(f'{ver}\n({info[0]})', (avg_tokens, avg_reward),
                    textcoords="offset points", xytext=(8, 5), fontsize=7, alpha=0.8)
    ax.set_xlabel('Mean Tokens per Rollout')
    ax.set_ylabel('Mean Reward')
    ax.set_title('Token-Accuracy Pareto Frontier Across Training Variants')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTDIR / 'fig3_pareto.png')
    plt.close()
    print("  fig3_pareto.png")


def fig4_vram_waterfall():
    fig, ax = plt.subplots(figsize=(8, 5))
    components = [
        ('Model (MXFP4)', 60),
        ('LoRA adapters', 0.3),
        ('Optimizer state', 1.2),
        ('Activations (40K ctx)', 28),
        ('Gradients', 2),
        ('CUDA workspace', 2),
    ]
    labels = [c[0] for c in components]
    values = [c[1] for c in components]
    colors = ['#3498db', '#2ecc71', '#e67e22', '#e74c3c', '#9b59b6', '#95a5a6']
    bottom = 0
    for i, (label, val) in enumerate(zip(labels, values)):
        ax.barh(0, val, left=bottom, height=0.6, color=colors[i], edgecolor='white', linewidth=1)
        if val > 2:
            ax.text(bottom + val/2, 0, f'{val:.1f} GB', ha='center', va='center', fontsize=9, fontweight='bold')
        bottom += val
    ax.axvline(x=96, color='red', linestyle='--', linewidth=2)
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.set_xlabel('VRAM (GB)')
    ax.set_title('GPU 0 Memory Budget (Training)')
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=f'{l} ({v:.1f} GB)') for l, v, c in zip(labels, values, colors)]
    legend_elements.append(plt.Line2D([0], [0], color='red', linestyle='--', label='96 GB limit'))
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTDIR / 'fig4_vram_waterfall.png')
    plt.close()
    print("  fig4_vram_waterfall.png")


def fig5_eval_progression(logs):
    if 'v3' not in logs:
        print("  SKIP fig5 (no v3 eval log)")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    rows = logs['v3']
    step_data = {}
    for row in rows:
        step = int(row['step'])
        if step not in step_data:
            step_data[step] = {'correct': 0, 'total': 0}
        step_data[step]['correct'] += int(row['correct'])
        step_data[step]['total'] += int(row['correct']) + int(row['wrong']) + int(row['none'])
    steps = sorted(step_data.keys())
    accuracy = [step_data[s]['correct'] / max(step_data[s]['total'], 1) * 100 for s in steps]
    ax.plot(steps, accuracy, 'o-', color='#e74c3c', linewidth=2, markersize=8, label='v3 (rank-16)')
    ax.axhline(y=69, color='#95a5a6', linestyle='--', alpha=0.5, label='Baseline (22/32 = 69%)')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Eval Accuracy (%)')
    ax.set_title('Eval Accuracy Over Training (rank-16, 4-problem canary)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(OUTDIR / 'fig5_eval_progression.png')
    plt.close()
    print("  fig5_eval_progression.png")


def fig6_submitted_model_training():
    """Training reward and tokens for the submitted model (v3, 20 steps)."""
    import os
    sub_env = os.environ.get("SUBMITTED_LOSS_CSV")
    submitted_csv = Path(sub_env) if sub_env else (Path.home() / "Downloads" / "loss_curve.csv")
    if not submitted_csv.exists():
        print("  SKIP fig6 (no submitted model loss_curve.csv)")
        return

    rows = []
    try:
        with open(submitted_csv) as f:
            for r in csv.DictReader(f):
                rows.append(r)
    except OSError:
        print("  SKIP fig6 (cannot read submitted model loss_curve.csv)")
        return

    # Split into runs at restarts
    runs = []
    current = []
    for r in rows:
        step = int(r['step'])
        if current and step <= int(current[-1]['step']):
            runs.append(current)
            current = []
        current.append(r)
    if current:
        runs.append(current)

    # Use the final/longest run
    final_run = max(runs, key=len)
    steps = [int(r['step']) for r in final_run]
    rewards = [float(r['reward']) for r in final_run]
    tokens = [int(r['tokens']) for r in final_run]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.bar(steps, rewards, color=['#2ecc71' if r > 0.5 else '#e74c3c' for r in rewards],
            alpha=0.8, edgecolor='white')
    ax1.axhline(y=sum(rewards)/len(rewards), color='#3498db', linestyle='--', linewidth=2,
                label=f'Mean: {sum(rewards)/len(rewards):.2f}')
    ax1.set_xlabel('Training Step')
    ax1.set_ylabel('Reward')
    ax1.set_title('Submitted Model: Reward per Step')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_ylim(0, 1.1)

    ax2.bar(steps, [t/1000 for t in tokens], color='#3498db', alpha=0.8, edgecolor='white')
    ax2.axhline(y=sum(tokens)/len(tokens)/1000, color='#e67e22', linestyle='--', linewidth=2,
                label=f'Mean: {sum(tokens)/len(tokens)/1000:.1f}K')
    ax2.axhline(y=20.4, color='#e74c3c', linestyle=':', linewidth=2, label='Baseline: 20.4K')
    ax2.set_xlabel('Training Step')
    ax2.set_ylabel('Tokens (K)')
    ax2.set_title('Submitted Model: Tokens per Step')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    fig.suptitle('Submitted Model Training (v3, rank-16, 20 steps, 12 samples/step)', fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTDIR / 'fig6_submitted_training.png')
    plt.close()
    print("  fig6_submitted_training.png")


def fig7_leaderboard_distribution():
    """Private leaderboard score distribution with Seth highlighted."""
    import os
    lb_env = os.environ.get("LEADERBOARD_CSV")
    lb_csv = Path(lb_env) if lb_env else (Path.home() / "Downloads" / "AIM03-2026-history - leaderboard.csv")

    scores = []
    if lb_csv.exists():
        try:
            with open(lb_csv) as f:
                for r in csv.DictReader(f):
                    ps = r.get('private_score', '')
                    if ps:
                        try:
                            scores.append(float(ps))
                        except ValueError:
                            pass
        except OSError:
            scores = []
    if not scores:
        # Published private leaderboard bin counts (n=3,451 scored teams; exact >=40.0 counts from writeup §6.7)
        published_bins = {
            0.0: 549, 15.0: 261,
            31.0: 3, 32.0: 3, 32.5: 5, 33.0: 4, 33.5: 13, 34.0: 7, 34.5: 9,
            35.0: 8, 35.5: 9, 36.0: 20, 36.5: 20, 37.0: 41, 37.5: 38,
            38.0: 69, 38.5: 111, 39.0: 150, 39.5: 205,
            40.0: 267, 40.5: 371, 41.0: 389, 41.5: 375, 42.0: 274,
            42.5: 147, 43.0: 72, 43.5: 27, 44.0: 4,
        }
        for score_val, count in published_bins.items():
            scores.extend([score_val] * count)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left: full distribution histogram
    bins = [x * 0.5 for x in range(0, 90)]
    ax1.hist(scores, bins=bins, color='#3498db', alpha=0.7, edgecolor='white')
    ax1.axvline(x=43.5, color='#e74c3c', linewidth=3, label='2bit Hacks: 43.5 (26th)')
    ax1.axvline(x=40.0, color='#95a5a6', linewidth=2, linestyle='--', label='Median: 40.0')
    ax1.set_xlabel('Private Score')
    ax1.set_ylabel('Number of Teams')
    ax1.set_title(f'Private Leaderboard Distribution (n={len(scores):,} scored / 4,138 total)')
    ax1.legend()
    ax1.set_xlim(30, 45)

    # Right: zoomed top tier
    top_scores = [s for s in scores if s >= 40]
    score_counts = Counter(top_scores)
    x = sorted(score_counts.keys())
    y = [score_counts[s] for s in x]
    colors = ['#e74c3c' if s == 43.5 else '#3498db' for s in x]
    ax2.bar(x, y, width=0.4, color=colors, alpha=0.8, edgecolor='white')
    for xi, yi in zip(x, y):
        ax2.text(xi, yi + 3, str(yi), ha='center', fontsize=8)
    ax2.set_xlabel('Private Score')
    ax2.set_ylabel('Number of Teams')
    ax2.set_title('Top Tier (≥40/50)')
    ax2.set_xlim(39.5, 44.5)

    # Annotate Seth
    ax2.annotate('2bit Hacks\n(26th place,\ntop 0.63%)', xy=(43.5, score_counts[43.5] + 12),
                 xytext=(43.5, score_counts[43.5] + 78),
                 ha='center',
                 arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=1.5),
                 fontsize=9, color='#e74c3c', fontweight='bold')

    fig.suptitle('AIMO3 Competition: Private Leaderboard', fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTDIR / 'fig7_leaderboard.png')
    plt.close()
    print("  fig7_leaderboard.png")


def fig8_base_model_comparison():
    """Teams with public=40 (base model harness): private score distribution vs Seth."""
    import os
    lb_env = os.environ.get("LEADERBOARD_CSV")
    lb_csv = Path(lb_env) if lb_env else (Path.home() / "Downloads" / "AIM03-2026-history - leaderboard.csv")
    if not lb_csv.exists():
        print("  SKIP fig8 (no leaderboard CSV)")
        return

    pub40_private = []
    try:
        with open(lb_csv) as f:
            for r in csv.DictReader(f):
                if r['public_score'] == '40' and r.get('private_score'):
                    try:
                        pub40_private.append(float(r['private_score']))
                    except ValueError:
                        pass
    except OSError:
        print("  SKIP fig8 (cannot read leaderboard CSV)")
        return
    if not pub40_private:
        print("  SKIP fig8 (no public=40 rows)")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    score_counts = Counter(pub40_private)
    x = sorted(score_counts.keys())
    x = [s for s in x if s >= 38]
    y = [score_counts[s] for s in x]
    colors = ['#e74c3c' if s == 43.5 else '#3498db' for s in x]
    ax.bar(x, y, width=0.4, color=colors, alpha=0.8, edgecolor='white')

    for xi, yi in zip(x, y):
        if yi > 0:
            ax.text(xi, yi + 1, str(yi), ha='center', fontsize=8)

    mean_score = sum(pub40_private) / len(pub40_private)
    ax.axvline(x=mean_score, color='#e67e22', linewidth=2, linestyle='--',
               label=f'Mean: {mean_score:.1f}')
    ax.axvline(x=43.5, color='#e74c3c', linewidth=2,
               label='2bit Hacks: 43.5')

    ax.set_xlabel('Private Score')
    ax.set_ylabel('Number of Teams')
    ax.set_title(f'Teams with Public Score = 40 (n={len(pub40_private)})\n'
                 f'Same public baseline → private score spread shows harness + training variance')
    ax.legend()
    ax.set_xlim(37.5, 44.5)

    # Add annotation
    above = sum(1 for s in pub40_private if s >= 43.5)
    ax.annotate(f'Only {above}/{len(pub40_private)} teams\nwith pub=40 reached 43.5+',
                xy=(43.5, score_counts.get(43.5, 0)),
                xytext=(42.0, max(y) * 0.8),
                arrowprops=dict(arrowstyle='->', color='#e74c3c'),
                fontsize=9, color='#e74c3c')

    fig.tight_layout()
    fig.savefig(OUTDIR / 'fig8_base_model_comparison.png')
    plt.close()
    print("  fig8_base_model_comparison.png")


if __name__ == '__main__':
    print("Generating figures...")
    curves = load_loss_curves()
    logs = load_eval_logs()
    print(f"  Loaded {len(curves)} loss curves, {len(logs)} eval logs")

    fig1_pass_at_k()
    if curves:
        fig2_learning_curves(curves)
        fig3_pareto(curves)
    fig4_vram_waterfall()
    if logs:
        fig5_eval_progression(logs)
    fig6_submitted_model_training()
    fig7_leaderboard_distribution()
    fig8_base_model_comparison()

    print(f"\nDone. Figures saved to {OUTDIR}/")
