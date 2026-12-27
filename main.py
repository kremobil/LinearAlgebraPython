from vector import Vector
import matplotlib.pyplot as plt

A = Vector(1, 2, -3)
B = Vector(4, 3, 4)

# fig, ax = plt.subplots()

A.plot(color='red')
B.plot(origin=A, color='blue')
(A + B).plot(color='green')

plt.show()
