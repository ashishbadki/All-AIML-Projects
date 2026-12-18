import math
import sys


def main():
    # Experiment 1: Decimal representation
    print("EXPERIMENT 1: FLOATING-POINT REPRESENTATION")

    a = 0.1
    b = 0.2
    c = 0.3

    print("0.1 + 0.2 =", a + b)
    print("0.3       =", c)
    print("Are they equal?", a + b == c)

    print("\nExact float representations:")
    print("0.1:", a.hex())
    print("0.2:", b.hex())
    print("0.3:", c.hex())

    # Experiment 2: Floating-point precision
    print("\nEXPERIMENT 2: FLOATING-POINT PRECISION")

    x = 1.0
    y = 1e16

    print("1.0 + 1e16 =", x + y)
    print("1e16 + 1.0 =", y + x)
    print("1e16 + 1.0 == 1e16?", y + x == y)

    # Experiment 3: Machine epsilon
    print("\nEXPERIMENT 3: MACHINE EPSILON")

    print("Machine epsilon:", sys.float_info.epsilon)
    print("Maximum float:", sys.float_info.max)
    print("Minimum positive normalized float:", sys.float_info.min)

    # Experiment 4: Absolute and Relative Error
    print("\nEXPERIMENT 4: ABSOLUTE AND RELATIVE ERROR")

    actual = 0.3
    computed = 0.1 + 0.2

    absolute_error = abs(actual - computed)
    relative_error = absolute_error / abs(actual)

    print("Actual value:", actual)
    print("Computed value:", computed)
    print("Absolute error:", absolute_error)
    print("Relative error:", relative_error)

    print("Is close (default)?", math.isclose(actual, computed))
    print(
        "Is close (strict)?",
        math.isclose(actual, computed, rel_tol=1e-17, abs_tol=0.0)
    )

    # Experiment 5: Overflow
    print("\nEXPERIMENT 5: OVERFLOW")

    large = sys.float_info.max

    print("Maximum float:", large)
    print("Maximum float * 2:", large * 2)

    # Experiment 6: Underflow
    print("\nEXPERIMENT 6: UNDERFLOW")

    small = 1e-308

    print("Small number:", small)
    print("Small number * 0.1:", small * 0.1)

    # Experiment 7: Subnormal numbers
    print("\nEXPERIMENT 7: SUBNORMAL NUMBERS")

    smallest_normal = sys.float_info.min
    smallest_subnormal = math.ulp(0.0)

    print("Smallest normal:", smallest_normal)
    print("Smallest subnormal:", smallest_subnormal)
    print("Is subnormal:", 0 < smallest_subnormal < smallest_normal)


    # Experiment 8: Dot Product Numerical Limitations
    print("\nEXPERIMENT 8: DOT PRODUCT LIMITATIONS")

    # Multiplication overflow
    a = 1e308
    b = 2.0

    print("Large multiplication:", a * b)
    print("Is infinite:", math.isinf(a * b))

    # Multiplication underflow
    a = 1e-200
    b = 1e-200

    print("Small multiplication:", a * b)
    print("Is zero:", a * b == 0.0)

    # Summation accuracy
    values = [1e16, 1.0, -1e16]

    print("Built-in sum:", sum(values))
    print("math.fsum:", math.fsum(values))


if __name__ == "__main__":
    main()
