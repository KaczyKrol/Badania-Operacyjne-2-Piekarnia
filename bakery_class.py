
import numpy as np

from matrix_class import Matrix, ScheduleMatrix, ProductMatrix
from product_list_class import ProductList


class BakerySimulator:

    def __init__(
        self,
        num_stations,
        num_ovens,
        products: ProductList,
        demand,
        start_hour=7,
        end_hour=18,
        slot_minutes=30
    ):

        self.num_stations = num_stations
        self.num_ovens = num_ovens

        self.products = products
        self.num_products = len(products)

        # Sprawdzenie ciągłości ID produktów.
        if products.ids != list(range(1, self.num_products + 1)):
            raise ValueError(
                "ID produktów muszą być kolejnymi liczbami od 1"
            )

        self.start_hour = start_hour
        self.end_hour = end_hour
        self.slot_minutes = slot_minutes

        self.num_slots = int(
            (end_hour - start_hour) * 60 / slot_minutes
        )

        self.D = ProductMatrix(demand, "D - Popyt")

        if self.D.shape != (self.num_products, self.num_slots):
            raise ValueError(
                "Niepoprawny rozmiar macierzy popytu D"
            )

        self.P = None
        self.B = None
        self.R = None
        self.S = None

        self.prepared_end = None
        self.unbaked = None

        self.p = None
        self.b = None

        self.profit = None

    # --------------------------------------------------
    # WALIDACJA
    # --------------------------------------------------

    def validate_schedules(self, p, b):

        if p.shape != (self.num_stations, self.num_slots):
            raise ValueError("Niepoprawny rozmiar harmonogramu p")

        if b.shape != (self.num_ovens, self.num_slots):
            raise ValueError("Niepoprawny rozmiar harmonogramu b")

        if np.any(p.data > self.num_products):
            raise ValueError("Nieznany produkt w harmonogramie p")

        if np.any(b.data > self.num_products):
            raise ValueError("Nieznany produkt w harmonogramie b")

        if np.any(b.data[:, 0] != 0):
            raise ValueError("Pierwszy slot pieców musi być zerowy")

    # --------------------------------------------------
    # PRZYGOTOWYWANIE I PIECZENIE
    # --------------------------------------------------

    def calculate_batches(self):

        T = self.num_slots
        K = self.num_products

        prepared = np.zeros((K, T), dtype=int)
        baked = np.zeros((K, T), dtype=int)

        # Zliczanie przygotowanych wsadów.
        for t in range(T):

            for station in range(self.num_stations):

                product_id = self.p[station, t]

                if product_id != 0:
                    prepared[product_id - 1, t] += 1

        # Zliczanie upieczonych wsadów.
        for t in range(T):

            for oven in range(self.num_ovens):

                product_id = self.b[oven, t]

                if product_id != 0:
                    baked[product_id - 1, t] += 1

        # P[t] oznacza liczbę wsadów dostępnych
        # na początku slotu t.
        P = np.zeros((K, T), dtype=int)

        for t in range(T):

            if t > 0:
                P[:, t] = (
                    P[:, t - 1]
                    - baked[:, t - 1]
                    + prepared[:, t - 1]
                )

            # Kontrola dostępności wsadów.
            if np.any(baked[:, t] > P[:, t]):

                product_index = np.argmax(
                    baked[:, t] > P[:, t]
                )

                raise ValueError(
                    f"Brak wsadów produktu "
                    f"{product_index + 1} w slocie {t}. "
                    f"Dostępne: {P[product_index, t]}, "
                    f"próba upieczenia: {baked[product_index, t]}"
                )

        # Stan magazynu wsadów po ostatnim slocie.
        prepared_end = (
            P[:, -1]
            - baked[:, -1]
            + prepared[:, -1]
        )

        self.prepared_end = prepared_end

        self.unbaked = ProductMatrix(
            prepared_end.reshape(-1, 1),
            "Nieupieczone wsady"
        )

        self.P = ProductMatrix(P, "P - Dostępne wsady")
        self.B = ProductMatrix(baked, "B - Upieczone wsady")

    # --------------------------------------------------
    # SPRZEDAŻ
    # --------------------------------------------------

    def calculate_sales(self):

        K = self.num_products
        T = self.num_slots

        # Dodatkowa kolumna oznacza stan po ostatnim slocie.
        R = np.zeros((K, T + 1), dtype=int)

        S = np.zeros((K, T), dtype=int)

        for k in range(K):

            product = self.products[k + 1]

            for t in range(T):

                # Sprzedaż tylko z magazynu dostępnego
                # na początku slotu.
                sold = min(
                    self.D[k, t],
                    R[k, t]
                )

                S[k, t] = sold

                # Produkty upieczone w slocie t
                # są dostępne dopiero w slocie t+1.
                R[k, t + 1] = (
                    R[k, t]
                    - sold
                    + self.B[k, t] * product.batch_size
                )

        self.R = ProductMatrix(R, "R - Magazyn produktów")
        self.S = ProductMatrix(S, "S - Sprzedaż")

    # --------------------------------------------------
    # FUNKCJA CELU
    # --------------------------------------------------

    def calculate_profit(self):

        # Przychód.
        revenue = 0

        for k in range(self.num_products):

            product = self.products[k + 1]

            sold_quantity = np.sum(self.S[k, :])

            revenue += sold_quantity * product.price

        # Koszt przygotowania wszystkich wsadów.
        prepared_batches = np.count_nonzero(
            self.p.data, axis=None
        )

        production_cost = 0

        for product_id in range(1, self.num_products + 1):

            product = self.products[product_id]

            batches = np.count_nonzero(
                self.p.data == product_id
            )

            production_cost += batches * product.batch_cost

        self.profit = revenue - production_cost

        return self.profit

    # --------------------------------------------------
    # URUCHOMIENIE SYMULACJI
    # --------------------------------------------------

    def simulate(self, p, b):

        self.p = p
        self.b = b

        self.validate_schedules(p, b)

        self.calculate_batches()
        self.calculate_sales()

        return self.calculate_profit()

    # --------------------------------------------------
    # RAPORT
    # --------------------------------------------------

    def print_results(self):

        print("\n========== HARMONOGRAMY ==========")

        self.p.print()
        self.b.print()

        print("\n========== MACIERZE ==========")

        self.P.print()
        self.B.print()
        self.D.print()
        self.R.print()
        self.S.print()

        self.unbaked.print()

        print("\n========== WYNIK ==========")

        print(f"Zysk: {self.profit:.2f}")

        print("\nPozostałe upieczone produkty:")

        for k in range(self.num_products):

            product = self.products[k + 1]

            print(
                f"{product.name}: {self.R[k, -1]}"
            )

        print("\nPozostałe nieupieczone wsady:")

        for k in range(self.num_products):

            product = self.products[k + 1]

            print(
                f"{product.name}: {self.prepared_end[k]}"
            )
