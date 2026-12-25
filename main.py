from vector import Vector
import matplotlib.pyplot as plt

A = Vector(1, 2)
B = Vector(4, 3)

fig, ax = plt.subplots()

A.plot(ax, color='red')
B.plot(ax, A, color='blue')
(A + B).plot(ax, color='green')

plt.show()
