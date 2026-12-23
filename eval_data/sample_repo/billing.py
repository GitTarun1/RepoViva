"""Pricing, discount, and tax calculation rules."""

DEFAULT_TAX_RATE = 0.18
MAX_DISCOUNT_PERCENT = 50.0


def apply_discount(subtotal: float, percent: float) -> float:
    """Apply a percentage discount capped between 0% and MAX_DISCOUNT_PERCENT."""
    if subtotal < 0:
        raise ValueError("Subtotal cannot be negative.")
    clamped = max(0.0, min(percent, MAX_DISCOUNT_PERCENT))
    return round(subtotal * (1.0 - clamped / 100.0), 2)


def compute_tax(amount: float, tax_rate: float = DEFAULT_TAX_RATE) -> float:
    """Compute sales tax rounded to two decimals."""
    if amount < 0 or tax_rate < 0:
        raise ValueError("Amount and tax_rate must be non-negative.")
    return round(amount * tax_rate, 2)


def calculate_invoice_total(subtotal: float, discount_percent: float = 0.0, tax_rate: float = DEFAULT_TAX_RATE) -> float:
    """Compute final payable invoice total after discount and tax."""
    discounted = apply_discount(subtotal, discount_percent)
    tax = compute_tax(discounted, tax_rate)
    return round(discounted + tax, 2)


def split_bill(total: float, people: int) -> float:
    """Split a total evenly across a positive number of people."""
    if people <= 0:
        raise ValueError("Number of people must be positive.")
    return round(total / people, 2)
