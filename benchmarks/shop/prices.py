"""Prices in cents."""
PRICES = {"apple": 50, "bread": 320, "milk": 140}
TAX_PERCENT = 10


def price_of(name):
    return PRICES[name]


def with_tax(cents):
    return cents + cents * TAX_PERCENT // 10
