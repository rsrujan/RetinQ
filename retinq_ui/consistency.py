def combine(a,b):
    if any(type(v) is not int or not 0 <= v <= 4 for v in (a,b)):
        raise ValueError("Expected two integer grades from 0 to 4.")
    gap = abs(a-b)
    return max(a,b), gap, ("Views agree" if gap == 0 else "Views differ")
