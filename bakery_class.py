import numpy as np

from matrix_class import Matrix, ScheduleMatrix, ProductMatrix
from product_list_class import Product


class BakerySimulator:

    def __init__(
        self,
        num_stations,
        num_ovens,
        products,
        demand,
        start_hour=7,
        end_hour=18,
        slot_minutes=30
    ):

        self.num_stations = num_stations
        self.num_ovens = num_ovens

        self.products = {
            product.id: product
            for product in products
        }

        self.num_products = len(products)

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

        # Pierwszy slot pieców musi być pusty.
        if np.any(b.data[:, 0] != 0):
            raise ValueError("Pierwszy slot pieców musi być zerowy")

    # --------------------------------------------------
    # PRZYGOTOWYWANIE I PIECZENIE
    # --------------------------------------------------

    def calculate_batches(self):

        T = self.num_slots
        K = self.num_products

        # Liczba przygotowanych wsadów w każdym slocie.
        prepared = np.zeros((K, T), dtype=int)

        # Liczba upieczonych wsadów w każdym slocie.
        baked = np.zeros((K, T), dtype=int)

        # Zliczanie przygotowanych wsadów.
        for t in range(T):

            for station in range(self.num_stations):

                product_id = self.p[station, t]

                if product_id != 0:
                    prepared[product_id - 1, t] += 1

        # Zliczanie pieczonych wsadów.
        for t in range(T):

            for oven in range(self.num_ovens):

                product_id = self.b[oven, t]

                if product_id != 0:
                    baked[product_id - 1, t] += 1

        # Macierz P: wsady dostępne na początku każdego slotu.
        P = np.zeros((K, T), dtype=int)

        # Stan magazynu wsadów po zakończeniu całego dnia.
        prepared_end = np.zeros(K, dtype=int)

        for t in range(T):

            # Na początku slotu mamy wsady z poprzednich slotów.
            if t == 0:
                P[:, t] = 0
            else:
                P[:, t] = (
                    P[:, t - 1]
                    - baked[:, t - 1]
                    + prepared[:, t - 1]
                )

            # Nie można upiec więcej wsadów niż posiadamy.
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

        # Macierze sprzedaży i magazynu.
        R = np.zeros((K, T), dtype=float)
        S = np.zeros((K, T), dtype=float)

        for k in range(K):

            product = self.products[k + 1]

            for t in range(T):

                # Stan magazynu z poprzedniego slotu.
                previous_stock = 0 if t == 0 else R[k, t - 1]

                # Liczba produktów dostępnych do sprzedaży.
                available = (
                    previous_stock
                    + self.B[k, t] * product.batch_size
                )

                # Faktyczna sprzedaż.
                sold = min(
                    self.D[k, t],
                    available
                )

                S[k, t] = sold

                # Pozostały magazyn.
                R[k, t] = available - sold

        self.R = ProductMatrix(R, "R - Magazyn produktów")
        self.S = ProductMatrix(S, "S - Sprzedaż")

    # --------------------------------------------------
    # FUNKCJA CELU
    # --------------------------------------------------

    def calculate_profit(self):

        revenue = 0
        production_cost = 0

        for k in range(self.num_products):

            product = self.products[k + 1]

            # Przychód z faktycznej sprzedaży.
            sold_quantity = np.sum(self.S[k, :])

            revenue += sold_quantity * product.price

            # Koszt wszystkich przygotowanych wsadów.
            # Także tych, które nie zostały upieczone.
            prepared_batches = (
                np.sum(self.P[k, :] - self.B[k, :])
                + np.sum(self.B[k, :])
            )

            # Powyższa suma odpowiada liczbie przygotowanych
            # wsadów tylko wtedy, gdy doliczymy także wsady
            # przygotowane w ostatnim slocie.
            prepared_batches = (
                np.sum(self.p.data == k + 1)
            )

            production_cost += (
                prepared_batches * product.batch_cost
            )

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

            print(
                f"{self.products[k + 1].name}: "
                f"{self.R[k, -1]}"
            )

        print("\nPozostałe nieupieczone wsady:")

        for k in range(self.num_products):

            print(
                f"{self.products[k + 1].name}: "
                f"{self.prepared_end[k]}"
            )