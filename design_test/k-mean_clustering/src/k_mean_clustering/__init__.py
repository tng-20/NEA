import numpy as np
import matplotlib.pyplot as plt
import csv

from random import randint
from math import sqrt, inf

def main() -> None:
    # Get data from csv file
    with open("embeddings.csv", "r") as file:
        reader = csv.reader(file)
        next(reader)
        points: list[tuple[float, float]] = [
            (float(x), float(y)) for x, y in reader
        ]
        x = np.array([point[0] for point in points])
        y = np.array([point[1] for point in points])

        file.close()

    # Plot visually
    plt.scatter(x, y)
    plt.savefig("vector.png")

    # Generate and plot centeroids
    k = 5
    no_change = True
    x_centeroids = [randint(int(min(x)), int(max(x))) for i in range(k)]
    y_centeroids = [randint(int(min(y)), int(max(y))) for i in range(k)]

    old_x_centeroids = []
    old_y_centeroids = []

    plt.scatter(x_centeroids, y_centeroids, color="red")
    plt.savefig("centeroids.png")

    while no_change:
        # Clear figure so can be updated
        plt.clf()

        clusters: dict[tuple[float, float], dict[str, list[float]]] = {
            (x_centeroids[i], y_centeroids[i]): {"x": [], "y": []}
            for i in range(k)
        }

        # Check if centeroids has changed
        if old_x_centeroids != x_centeroids and old_y_centeroids != y_centeroids:
            # Get the closest centeroid for each data point
            for e in range(x.size):
                greatest = inf
                max_kp = 0
                for kp in range(k):
                    similarity = sqrt(((x[e] - x_centeroids[kp]) ** 2) + ((y[e] - y_centeroids[kp]) ** 2))
                    if similarity < greatest:
                        greatest = similarity
                        max_kp = kp
                clusters[(x_centeroids[max_kp], y_centeroids[max_kp])]["x"].append(x[e])
                clusters[(x_centeroids[max_kp], y_centeroids[max_kp])]["y"].append(y[e])

            # Plot clusters
            colours = [
                "red", "green", "blue", "cyan", "magenta",
                "gold", "orange", "purple", "lime", "teal",
                "brown", "pink", "navy", "coral", "olive",
                "indigo", "turquoise", "crimson", "salmon",
                "darkorange"
            ]
            for kp in range(k):
                plt.scatter(clusters[(x_centeroids[kp], y_centeroids[kp])]["x"], clusters[(x_centeroids[kp], y_centeroids[kp])]["y"], color=colours[kp])
                plt.scatter(x_centeroids[kp], y_centeroids[kp], color="k")
            plt.savefig("clusters.png")

            old_x_centeroids = x_centeroids
            old_y_centeroids = y_centeroids

            x_centeroids = []
            y_centeroids = []

            # Get mean centeroids for each cluster
            # Update centeroids
            for kp in range(k):
                if len(clusters[(old_x_centeroids[kp], old_y_centeroids[kp])]["x"]) != 0:
                    avx = sum(clusters[(old_x_centeroids[kp], old_y_centeroids[kp])]["x"]) / len(clusters[(old_x_centeroids[kp], old_y_centeroids[kp])]["x"])
                    avy = sum(clusters[(old_x_centeroids[kp], old_y_centeroids[kp])]["y"]) / len(clusters[(old_x_centeroids[kp], old_y_centeroids[kp])]["y"])
                else:
                    avx = randint(int(min(x)), int(max(x)))
                    avy = randint(int(min(y)), int(max(y)))
                x_centeroids.append(avx)
                y_centeroids.append(avy)

        else:
            # Stop the loop
            no_change = False
