import numpy as np
import os
import matplotlib.pyplot as plt


class VanillaGD:
    """기본 경사하강법: p = p - lr * grad"""

    def __init__(self, lr=0.1):
        """보폭(lr)을 저장한다."""
        self.lr = lr

    def step(self, p, grad):
        """한 걸음 이동한 새 위치를 반환한다."""
        return p - self.lr * grad

class Momentum:
    """모멘텀: v = beta * v + grad,  p = p - lr * v"""

    def __init__(self, lr=0.1, beta=0.9):
        """보폭, 관성 계수, 처음 속도(0)를 저장한다."""
        self.lr = lr
        self.beta = beta
        self.v = 0

    def step(self, p, grad):
        """속도를 갱신하고 새 위치를 반환한다."""
        self.v = self.beta * self.v + grad
        return p - self.lr * self.v

def run(optimizer, start, steps=100):
    """x^2 + y^2 에서 최적화하며 지나온 위치들을 (steps+1, 2)로 반환한다."""
    p = np.array(start, dtype=float)
    path = [p]
    for i in range(steps):
        p = optimizer.step(p, 2 * p)
        path.append(p)
    return np.array(path)


def plot_path(path, filename, lim=6):
    """등고선 위에 수렴 경로를 점선으로 그려 저장한다."""
    line = np.linspace(-lim, lim, 200)
    X, Y = np.meshgrid(line, line)
    plt.figure(figsize=(6, 6))
    plt.contour(X, Y, X ** 2 + Y ** 2, levels=20)
    plt.plot(path[:, 0], path[:, 1], "o--", color="red", markersize=3)
    plt.title(filename)
    os.makedirs("outputs", exist_ok=True)
    plt.savefig(f"outputs/{filename}.png")
    plt.show()

def plot_distance():
    """lr=0.1과 lr=1.1의 걸음별 원점까지 거리를 비교한다."""
    plt.figure()
    for lr in [0.1, 1.1]:
        path = run(VanillaGD(lr=lr), [5, 5], steps=10)
        distance = np.linalg.norm(path, axis=1)      # 걸음마다 거리
        plt.plot(distance, "o-", label=f"lr={lr}")
    plt.xlabel("step")
    plt.ylabel("distance to origin")
    plt.legend()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/gd_distance.png")
    plt.show()

def plot_compare(path_gd, path_m, filename):
    """VanillaGD와 Momentum의 경로를 한 그림에 겹쳐 저장한다."""
    line = np.linspace(-6, 6, 200)
    X, Y = np.meshgrid(line, line)
    plt.figure(figsize=(6, 6))
    plt.contour(X, Y, X ** 2 + Y ** 2, levels=20)
    plt.plot(path_m[:, 0], path_m[:, 1], "o-", color="blue",
        linewidth=5, markersize=9, alpha=0.4, label="Momentum")
    plt.plot(path_gd[:, 0], path_gd[:, 1], "o--", color="red",
         linewidth=1.5, markersize=4, label="VanillaGD")
    plt.legend()
    plt.title(filename)
    os.makedirs("outputs", exist_ok=True)
    plt.savefig(f"outputs/{filename}.png")
    plt.show()

def plot_ellipse(lr=0.01):
    """f = x^2 + 10y^2 에서 두 옵티마이저의 경로를 비교한다."""
    line = np.linspace(-6, 6, 200)
    X, Y = np.meshgrid(line, line)
    plt.figure(figsize=(6, 6))
    plt.contour(X, Y, X ** 2 + 10 * Y ** 2, levels=20)

    for optimizer, color in [(VanillaGD(lr), "red"), (Momentum(lr), "blue")]:
        p = np.array([5.0, 5.0])
        path = [p]
        for i in range(100):
            grad = np.array([2, 20]) * p      # (2x, 20y)
            p = optimizer.step(p, grad)
            path.append(p)
        path = np.array(path)
        name = type(optimizer).__name__       # 클래스 이름
        plt.plot(path[:, 0], path[:, 1], "o--", color=color, markersize=3, label=name)
        print(name, "거리:", np.linalg.norm(path[-1]))

    plt.legend()
    plt.title(f"x^2 + 10y^2, lr={lr}")
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/compare_ellipse.png")
    plt.show()

if __name__ == "__main__":
    path = run(VanillaGD(lr=0.1), [5, 5])
    print("최종 위치:", path[-1])
    print("원점까지 거리:", np.linalg.norm(path[-1]))
    plot_path(path, "gd_path")
    path = run(VanillaGD(lr=1.1), [5, 5], steps=10)
    plot_path(path, "gd_diverge", lim=35)
    
    path_m = run(Momentum(lr=0.1, beta=0.9), [5, 5])
    print("Momentum 최종 위치:", path_m[-1])
    print("Momentum 거리:", np.linalg.norm(path_m[-1]))
    plot_path(path_m, "momentum_path")

    plot_compare(run(VanillaGD(lr=0.1), [5, 5]), path_m, "compare_circle")
    plot_ellipse()