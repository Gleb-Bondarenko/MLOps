import math


def calculate_ph(h3o_concentration: float) -> float:
    """Calculate pH from hydronium ion concentration in mol/L
    Args:
        h3o_concentration: Hydronium ion concentration in mol/L
    Returns:
        Calculated pH value
    Raises:
        ValueError: If the concentration is not positive
    """
    if h3o_concentration <= 0:
        raise ValueError("Concentration must be positive")

    return -math.log10(h3o_concentration)


if __name__ == "__main__":
    concentrations = [
        1e-3,  # Acidic solution
        1e-7,  # Neutral water at 25 °C (approximately)
        1e-9,  # Basic solution
    ]

    for concentration in concentrations:
        ph = calculate_ph(concentration)
        print(f"[H3O+] = {concentration:.1e} mol/L -> pH = {ph:.2f}")
