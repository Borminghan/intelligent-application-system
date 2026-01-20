import matplotlib.pyplot as plt
epochs = [1, 2, 3]

metrics = {
    "accuracy": {
        "CE":        [0.9477, 0.9447, 0.9365],
        "Focal":     [0.9375, 0.9385, 0.9518],
        "Smoothing": [0.9375, 0.9385, 0.9498],
    },
    "precision": {
        "CE":        [0.9346, 0.8797, 0.8599],
        "Focal":     [0.8767, 0.8631, 0.8953],
        "Smoothing": [0.8767, 0.8648, 0.8928],
    },
    "recall": {
        "CE":        [0.8286, 0.9002, 0.9323],
        "Focal":     [0.8353, 0.8923, 0.8985],
        "Smoothing": [0.8354, 0.8789, 0.8939],
    },
    "f1": {
        "CE":        [0.8634, 0.8893, 0.8862],
        "Focal":     [0.8524, 0.8760, 0.8969],
        "Smoothing": [0.8524, 0.8715, 0.8933],
    },
    "f1_Entailment": {
        "CE":        [0.9530, 0.9479, 0.9358],
        "Focal":     [0.9443, 0.9448, 0.9533],
        "Smoothing": [0.9443, 0.9453, 0.9513],
    },
    "f1_Contradiction": {
        "CE":        [0.6462, 0.7314, 0.7317],
        "Focal":     [0.6259, 0.6961, 0.7425],
        "Smoothing": [0.6259, 0.6821, 0.7350],
    },
    "f1_NotMentioned": {
        "CE":        [0.9910, 0.9884, 0.9910],
        "Focal":     [0.9872, 0.9871, 0.9949],
        "Smoothing": [0.9872, 0.9871, 0.9936],
    },
}
styles = {
    "CE":        {"color": "tab:blue",  "marker": "o"},
    "Focal":     {"color": "tab:orange","marker": "s"},
    "Smoothing": {"color": "tab:green", "marker": "^"},
}

for metric_name, metric_data in metrics.items():
    plt.figure(figsize=(6, 4))
    
    for loss_name, values in metric_data.items():
        plt.plot(
            epochs,
            values,
            label=loss_name,
            linewidth=2,
            markersize=6,
            **styles[loss_name]
        )

    plt.title(metric_name)
    plt.xlabel("Epoch")
    plt.ylabel(metric_name)
    plt.ylim(0.6, 1)
    plt.xticks(epochs)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.show()
