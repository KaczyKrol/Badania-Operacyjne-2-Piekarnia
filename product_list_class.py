from dataclasses import dataclass


@dataclass
class Product:
    id: int
    name: str
    batch_size: int
    price: float
    unit_cost: float

    @property
    def batch_cost(self):
        return self.batch_size * self.unit_cost


class ProductList:

    def __init__(self, products=None):
        self.products = {}

        if products:
            for product in products:
                self.add(product)

    def add(self, product):
        if product.id <= 0:
            raise ValueError("ID produktu musi być dodatnie")

        if product.id in self.products:
            raise ValueError("Produkt o takim ID już istnieje")

        self.products[product.id] = product

    def get(self, product_id):
        return self.products[product_id]

    def __getitem__(self, product_id):
        return self.get(product_id)

    def __len__(self):
        return len(self.products)

    def __iter__(self):
        return iter(self.products.values())

    @property
    def ids(self):
        return list(self.products.keys())

    @property
    def batch_sizes(self):
        return [p.batch_size for p in self]

    @property
    def prices(self):
        return [p.price for p in self]

    @property
    def unit_costs(self):
        return [p.unit_cost for p in self]

    @property
    def batch_costs(self):
        return [p.batch_cost for p in self]