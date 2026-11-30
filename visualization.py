import matplotlib.pyplot as plt


def plot_nb_tuning(k_values, k_scores, smoothing_values, smoothing_scores):
    # Display both Gaussian Naive Bayes tuning experiments.

    # Create one figure with two plots arranged horizontally.
    fig, axes = plt.subplots(1, 2, figsize = (12, 5))

    # ---------- Plot 1: Feature Selection ----------
    axes[0].plot(k_values, k_scores, marker='o')

    axes[0].set_title("Feature Selection")
    axes[0].set_xlabel("Number of Selected Genes")
    axes[0].set_ylabel("Validation Macro F1-Score")

    axes[0].set_xticks(k_values)
    axes[0].grid(True)

    # ---------- Plot 2: Var Smoothing ----------
    axes[1].plot(smoothing_values, smoothing_scores, marker = 'o')

    axes[1].set_title("Var Smoothing")
    axes[1].set_xlabel("Var Smoothing")
    axes[1].set_ylabel("Validation Macro F1-Score")

    # Use a logarithmic scale because smoothing values span several powers of ten.
    axes[1].set_xscale("log")
    axes[1].grid(True)

    # Overall figure title and layout.
    fig.suptitle("Gaussian Naive Bayes Hyperparameter Tuning")
    plt.tight_layout()
    plt.show()


def plot_dt_tuning(depth_values, split_values, dt_results):
    # Display both Decision Tree tuning experiments.

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ---------- Plot 1: Max Depth ----------
    depth_positions = range(len(depth_values))
    depth_labels = [str(depth) for depth in depth_values]

    # Each line represents a different min_samples_split value.
    for split in split_values:
        scores = [dt_results[(depth, split)] for depth in depth_values]

        axes[0].plot(depth_positions, scores, marker='o', label=f"min_samples_split = {split}")

    axes[0].set_title("Maximum Tree Depth")
    axes[0].set_xlabel("Max Depth")
    axes[0].set_ylabel("Validation Macro F1-Score")
    axes[0].set_xticks(list(depth_positions))
    axes[0].set_xticklabels(depth_labels)
    axes[0].grid(True)
    axes[0].legend()

    # ---------- Plot 2: Minimum Samples Split ----------
    # Each line represents a different max_depth value.
    for depth in depth_values:
        scores = [dt_results[(depth, split)] for split in split_values]

        axes[1].plot(split_values, scores, marker='o', label=f"max_depth = {depth}")

    axes[1].set_title("Minimum Samples to Split")
    axes[1].set_xlabel("Min Samples Split")
    axes[1].set_ylabel("Validation Macro F1-Score")
    axes[1].set_xticks(split_values)
    axes[1].grid(True)
    axes[1].legend()

    fig.suptitle("Decision Tree Hyperparameter Tuning")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    plt.show()
