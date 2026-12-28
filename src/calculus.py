def f(x):
    """f(x) = x^2"""
    return x ** 2


def numerical_derivative(func, x, h=1e-5):
    """중심차분법: (func(x+h) - func(x-h)) / (2h)"""
    return (func(x+h) - func(x-h)) / (2 * h)


if __name__ == "__main__":
    value = numerical_derivative(f, 3)
    error = abs(value - 6)
    print(f"수치 미분={value:.6f}, 해석적 미분=6, 오차={error:.2e}")