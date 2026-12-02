import numpy as np


class Matrix:
    def __init__(self, data, name="Matrix"):
        self.data = np.array(data)
        self.name = name

        if self.data.ndim != 2:
            raise ValueError(f"{name} musi być macierzą 2D")

    @property
    def shape(self):
        return self.data.shape

    @property
    def rows(self):
        return self.data.shape[0]

    @property
    def cols(self):
        return self.data.shape[1]

    def __getitem__(self, key):
        return self.data[key]

    def __setitem__(self, key, value):
        self.data[key] = value

    def __str__(self):
        return f"{self.name}:\n{self.data}"

    def print(self):
        print(self)


class ScheduleMatrix(Matrix):
    """
    Harmonogram stanowisk lub pieców.

    Wartość 0 = brak pracy.
    Wartość k = wsad produktu o numerze k.
    """

    def __init__(self, data, name="Schedule"):
        super().__init__(data, name)

        if not np.issubdtype(self.data.dtype, np.integer):
            raise ValueError("Harmonogram musi zawierać liczby całkowite")

        if np.any(self.data < 0):
            raise ValueError("Harmonogram nie może zawierać wartości ujemnych")


class ProductMatrix(Matrix):
    """
    Macierz dotycząca ilości produktów lub wsadów.
    """

    def __init__(self, data, name="ProductMatrix"):
        super().__init__(data, name)

        if np.any(self.data < 0):
            raise ValueError("Ilości nie mogą być ujemne")