"""A shopping cart."""
from prices import price_of, with_tax


class Cart:
    def __init__(self):
        self.items = {}

    def add(self, name, count=1):
        self.items[name] = count

    def remove(self, name, count=1):
        self.items[name] -= count
        if self.items[name] < 0:
            del self.items[name]

    def total(self):
        return with_tax(sum(price_of(n) for n, c in self.items.items()))
