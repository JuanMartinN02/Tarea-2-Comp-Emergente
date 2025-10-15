# Tarea 2 (Multilayer Perceptron)
# Made by Juan Martin C.I: 29577475
# Universidad Metropolitana de Venezuela

import csv
import math
import random
import pickle
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# CSV Reader
def readCsv(path):
    data = []
    with open(path, 'r') as file:
        reader = csv.reader(file)

        try:
            first_row = next(reader)
        except StopIteration:
            return []

        # Check if first row is header
        try:
            [float(x.strip()) for x in first_row]
            data.append([float(x.strip()) for x in first_row])
        except:
            pass  # skip header

        for row in reader:
            if row:
                nums = [float(x.strip()) for x in row]
                data.append(nums)

    return data

# Data utilities
def splitXY(data):
    X = [row[:-1] for row in data]
    Y = [row[-1] for row in data]
    return X, Y

def getUniqueClasses(Y):
    unique = []
    for val in Y:
        if val not in unique:
            unique.append(val)
    unique.sort()
    mapping = {val: i for i, val in enumerate(unique)}
    return unique, mapping

def oneHotEncode(Y, mapping):
    one_hot = []
    for val in Y:
        vec = [0.0] * len(mapping)
        vec[mapping[val]] = 1.0
        one_hot.append(vec)
    return one_hot

# MLP Class
class MLP:

    def __init__(self, nInputs, nOutputs, nHiddenLayers, nHiddenNeurons):
        # Attributes
        self.nInputs = nInputs
        self.nOutputs = nOutputs
        self.nHiddenLayers = nHiddenLayers
        self.nHiddenNeurons = nHiddenNeurons

        # Structure of the network example: [2,3,3,1]
        mlpSize = [nInputs] + [nHiddenNeurons] * nHiddenLayers + [nOutputs]

        # Initialize weights and biases
        self.weights = []
        self.biases = []

        for i in range(len(mlpSize) - 1):
            layerWeights = []
            for j in range(mlpSize[i+1]):
                neuronWeights = []
                for k in range(mlpSize[i]):
                    neuronWeights.append(random.uniform(-1.0, 1.0))
                layerWeights.append(neuronWeights)
            self.weights.append(layerWeights)

            layerBiases = []
            for j in range(mlpSize[i+1]):
                layerBiases.append(random.uniform(-1.0, 1.0))
            self.biases.append(layerBiases)

    # Activation function
    def sigmoid(self, x):
        if x < -500:
            return 0.0
        return 1.0 / (1.0 + math.exp(-x))

    def sigmoidDerivative(self, y):
        return y * (1.0 - y)

    # Forward propagation
    def forward(self, inputs):
        activations = [inputs[:]]

        for l in range(len(self.weights)):
            newLayer = []
            for j in range(len(self.weights[l])):  # Each neuron in next layer
                s = 0.0
                for k in range(len(self.weights[l][j])):  # Each input connection
                    s += self.weights[l][j][k] * activations[-1][k]
                s += self.biases[l][j]
                newLayer.append(self.sigmoid(s))
            activations.append(newLayer)

        return activations

    # Backward propagation
    def backward(self, activations, expected, learningRate=0.1):
        deltas = []

        output = activations[-1]
        error = []

        # Compute output error
        if isinstance(expected, list):
            for i in range(len(expected)):
                error.append(expected[i] - output[i])
        else:
            error.append(expected - output[0])

        deltaOut = []
        for i in range(len(error)):
            deltaOut.append(error[i] * self.sigmoidDerivative(output[i]))
        deltas.append(deltaOut)

        # Backpropagate through hidden layers
        for l in range(len(self.weights) - 2, -1, -1):
            layer = activations[l+1]
            nextWeights = self.weights[l+1]
            nextDeltas = deltas[-1]
            errorHidden = []

            for i in range(len(layer)):
                e = 0.0
                for j in range(len(nextWeights)):
                    e += nextWeights[j][i] * nextDeltas[j]
                errorHidden.append(e)

            deltaHidden = []
            for i in range(len(layer)):
                deltaHidden.append(errorHidden[i] * self.sigmoidDerivative(layer[i]))
            deltas.append(deltaHidden)

        deltas.reverse()

        # Update weights and biases
        for l in range(len(self.weights)):
            for i in range(len(self.weights[l])):
                for j in range(len(self.weights[l][i])):
                    self.weights[l][i][j] += learningRate * deltas[l][i] * activations[l][j]
                self.biases[l][i] += learningRate * deltas[l][i]

    # Train
    def train(self, X, Y, epochs, learningRate=0.1):
        msePerEpoch = []
        for e in range(epochs):
            totalError = 0.0
            for x, y in zip(X, Y):
                acts = self.forward(x)
                self.backward(acts, y, learningRate)
                output = acts[-1]

                if isinstance(y, list):
                    for i in range(len(y)):
                        totalError += (y[i] - output[i]) ** 2
                else:
                    totalError += (y - output[0]) ** 2

            mse = totalError / len(X)
            msePerEpoch.append(mse)
            print(f"Época {e+1}/{epochs} - Error MSE: {mse:.4f}")

        return msePerEpoch

    # Prediction
    def predict(self, x):
        outputs = self.forward(x)[-1]
        if self.nOutputs == 1:
            return int(round(outputs[0]))
        else:
            return outputs.index(max(outputs))

    # Save and Load
    def save(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(filename):
        with open(filename, 'rb') as f:
            return pickle.load(f)

# Plotting
def plotData(X, Y, title):
    dim = len(X[0])
    colors = [int(y) for y in Y]

    if dim >= 3:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        xs = [row[0] for row in X]
        ys = [row[1] for row in X]
        zs = [row[2] for row in X]
        sc = ax.scatter(xs, ys, zs, c=colors, cmap='tab10')
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_zlabel("x3")
        plt.title(title)
        plt.colorbar(sc, label="Clase")
    elif dim == 2:
        xs = [row[0] for row in X]
        ys = [row[1] for row in X]
        plt.scatter(xs, ys, c=colors, cmap='tab10')
        plt.title(title)
        plt.xlabel("x1")
        plt.ylabel("x2")
        plt.colorbar(label="Clase")
    else:
        plt.scatter(range(len(X)), [row[0] for row in X], c=colors, cmap='tab10')
        plt.title(title)
        plt.xlabel("Índice")
        plt.ylabel("x1")
        plt.colorbar(label="Clase")

def plotCorrect(X, Ytrue, Ypred):
    matches = ['green' if t == p else 'red' for t, p in zip(Ytrue, Ypred)]

    if len(X[0]) >= 3:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        xs = [row[0] for row in X]
        ys = [row[1] for row in X]
        zs = [row[2] for row in X]
        ax.scatter(xs, ys, zs, c=matches)
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_zlabel("x3")
        plt.title("Resultados correctos (verde) / incorrectos (rojo)")

    elif len(X[0]) == 2:
        xs = [row[0] for row in X]
        ys = [row[1] for row in X]
        plt.scatter(xs, ys, c=matches)
        plt.title("Resultados correctos (verde) / incorrectos (rojo)")
        plt.xlabel("x1")
        plt.ylabel("x2")

    else:  # caso 1D
        xs = [row[0] for row in X]
        ys = [0] * len(X)  # todos en la misma línea
        plt.scatter(xs, ys, c=matches)
        plt.title("Resultados correctos (verde) / incorrectos (rojo)")
        plt.xlabel("x1")
        plt.ylabel("y (fijo)")

def plotError(errors):
    plt.figure()  
    plt.plot(range(1, len(errors) + 1), errors, marker='o')
    plt.xlabel("Época")
    plt.ylabel("Error promedio")
    plt.title("Evolución del error durante el entrenamiento")
    plt.grid(True)
    plt.show()
    
def plotConfusionMatrix(matrix):
    plt.matshow(matrix, cmap='Blues')
    plt.title("Matriz de confusión")
    plt.colorbar()

# Main Program
def main():
    print("Bienvenido al Perceptrón Multicapa (Tarea 2)")

    while True:
        print("\n1. Crear nuevo perceptrón")
        print("2. Cargar perceptrón desde archivo")
        print("3. Salir")
        choice = input("Seleccione una opción: ").strip()

        if choice == "3":
            print("Saliendo del programa...")
            break

        if choice == "1":
            nInputs = int(input("Número de neuronas de entrada: "))
            nOutputs = int(input("Número de neuronas de salida: "))
            nHiddenLayers = int(input("Número de capas ocultas: "))
            nHiddenNeurons = int(input("Número de neuronas por capa: "))

            mlp = MLP(nInputs, nOutputs, nHiddenLayers, nHiddenNeurons)
            print("Perceptrón creado con éxito.")

        elif choice == "2":
            filename = input("Nombre del archivo (.pkl): ").strip()
            mlp = MLP.load(filename)
            print("Perceptrón cargado correctamente.")

        else:
            print("Opción inválida.")
            continue

        while True:
            print("\n1. Entrenar la red")
            print("2. Probar la red")
            print("3. Guardar la red")
            print("4. Volver al menú principal")
            subChoice = input("Seleccione una opción: ").strip()

            if subChoice == "4":
                break

            elif subChoice == "1":
                trainFile = input("Archivo de entrenamiento (CSV): ").strip()
                data = readCsv(trainFile)
                if not data:
                    print("Archivo vacío o inválido.")
                    continue

                X, Y = splitXY(data)
                if len(X[0]) != mlp.nInputs:
                    print("Error: número de entradas del archivo no coincide con la red.")
                    continue

                unique, mapping = getUniqueClasses(Y)
                if mlp.nOutputs == 1:
                    Yready = [int(v) for v in Y]
                else:
                    Yready = oneHotEncode(Y, mapping)

                epochs = int(input("Número de épocas: "))
                lr = float(input("Tasa de aprendizaje (ej: 0.1): ") or 0.1)

                errors = mlp.train(X, Yready, epochs, lr)

                predictions = [mlp.predict(x) for x in X]
                Ytrue = [int(v) for v in Y]

                plotData(X, Ytrue, "Datos de entrenamiento (clases reales)")
                plotCorrect(X, Ytrue, predictions)
                plotError(errors)
                plt.show()

            elif subChoice == "2":
                testFile = input("Archivo de prueba (CSV): ").strip()
                data = readCsv(testFile)
                if not data:
                    print("Archivo vacío o inválido.")
                    continue

                X, Y = splitXY(data)
                if len(X[0]) != mlp.nInputs:
                    print("Error: número de entradas del archivo no coincide con la red.")
                    continue

                Ytrue = [int(v) for v in Y]
                predictions = [mlp.predict(x) for x in X]

                # Confusion matrix
                nClasses = max(max(Ytrue), max(predictions)) + 1
                matrix = [[0 for _ in range(nClasses)] for __ in range(nClasses)]
                for t, p in zip(Ytrue, predictions):
                    matrix[t][p] += 1

                plotData(X, Ytrue, "Datos de prueba (clases reales)")
                plotCorrect(X, Ytrue, predictions)
                plotConfusionMatrix(matrix)
                plt.show()

            elif subChoice == "3":
                filename = input("Nombre del archivo para guardar: ").strip()
                mlp.save(filename)
                print("Red guardada correctamente en", filename)

            else:
                print("Opción inválida.")

main()