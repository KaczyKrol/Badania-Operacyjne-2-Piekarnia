import numpy as np

from product_list_class import Product
from matrix_class import ScheduleMatrix
from bakery_class import BakerySimulator


# --------------------------------
# PRODUKTY
# --------------------------------

products = [
    Product(
        id=1,
        name="Bulki",
        batch_size=100,
        price=1.00,
        unit_cost=0.40
    ),

    Product(
        id=2,
        name="Chleb",
        batch_size=20,
        price=5.00,
        unit_cost=2.00
    )
]


# --------------------------------
# POPYT
# --------------------------------

# 22 sloty, od 7:00 do 18:00.
D = np.zeros((2, 22))

# Popyt na bułki.
D[0, 3:] = 80

# Popyt na chleb.
D[1, 3:] = 15


# --------------------------------
# HARMONOGRAM STANOWISK
# --------------------------------

p = ScheduleMatrix(
    [
        [1, 1, 2, 0, 1, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],

        [2, 0, 1, 0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    ],
    "p - Stanowiska"
)


# --------------------------------
# HARMONOGRAM PIECÓW
# --------------------------------

b = ScheduleMatrix(
    [
        [0, 1, 2, 1, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],

        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    ],
    "b - Piece"
)


# --------------------------------
# SYMULACJA
# --------------------------------

bakery = BakerySimulator(
    num_stations=2,
    num_ovens=2,
    products=products,
    demand=D
)

profit = bakery.simulate(p, b)

bakery.print_results()


