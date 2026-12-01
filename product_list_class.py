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

    def __str__(self):
        return (
            f"{self.name}: "
            f"wsad={self.batch_size}, "
            f"cena={self.price}, "
            f"koszt jednostkowy={self.unit_cost}"
        )